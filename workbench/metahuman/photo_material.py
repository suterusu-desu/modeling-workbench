"""Recover exposed skin from matching photo/render pairs in a shared orthographic grid."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import LinearNDInterpolator

from ..hair_author.projection import Mesh, project
from ..likeness_audit.audit import FRONTAL, VIEWS, read, save
from ..likeness_audit.features import Landmarks, rgb
from ..likeness_audit.surface import aligned_original
from ..skin_transfer import cast
from .identity_review import stroma


def remap_control(shape, target, source):
    """Inverse piecewise-affine registration in image space, never on the rest mesh."""
    h, w = shape
    edge = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
    target = np.vstack([target, edge])
    delta = np.vstack([source, edge]) - target
    # Interpolate the slowly varying warp on a coarse grid. Sample the original
    # photograph at full resolution once so freckles survive registration.
    y, x = np.mgrid[0:h:4, 0:w:4]
    shift = LinearNDInterpolator(target, delta, fill_value=0)(x, y).astype("f4")
    yy, xx = np.mgrid[:h, :w].astype("f4")
    shift = cv2.remap(
        shift, xx / 4, yy / 4, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return xx + shift[..., 0], yy + shift[..., 1]


def iris(root, floor, photo, control, photo_lm, control_lm):
    native = np.asarray(
        Image.open(
            next((root / "ue-dcc-export").glob("*/Maps/Eyes_Color.png"))
        ).convert("RGB")
    )
    h, w = native.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    radius = np.hypot((xx + 0.5) / w - 0.5, (yy + 0.5) / h - 0.5)
    band = np.clip((radius - 0.035) / 0.018, 0, 1) * np.clip(
        (0.157 - radius) / 0.019, 0, 1
    )
    prior = read(floor / "lookdev/iris.json")
    results = {}
    for name, center in (("eyeLeft", 473), ("eyeRight", 468)):

        def measure(im, lm):
            ring = lm[center + 1 : center + 5]
            r = np.median(np.linalg.norm(ring - lm[center], axis=1))
            return np.asarray(stroma(im, (*lm[center], r)))

        target, measured = measure(photo, photo_lm), measure(control, control_lm)
        old = np.array(prior[name]["native_gain"])
        gain = np.clip(old * target / np.maximum(measured, 1), 0.12, 1.0)
        image = native * (1 + band[..., None] * (gain - 1))
        Image.fromarray(image.round().clip(0, 255).astype("u1")).save(
            root / "lookdev" / (name + ".png")
        )
        results[name] = dict(
            photo_rgb=target.tolist(),
            control_rgb=measured.tolist(),
            native_gain=gain.tolist(),
        )
    save(root / "lookdev/iris.json", results)


def follicle_support(root, cam, depth):
    """Coverage of the real attached facial hair, intersected with camera visibility."""
    packet = root / "facial-hair/attachment.npz"
    if not packet.is_file():
        return np.zeros_like(depth)
    field = np.zeros_like(depth)
    axis = np.array(cam["toward_camera"])
    with np.load(packet) as hairs:
        for name in ("Moustache", "JawStubble", "Goatee", "Brows"):
            line = hairs[name]
            p = line.reshape(-1, 3)
            x, y = project(cam, p).round().astype(int).T
            x = x.clip(0, depth.shape[1] - 1)
            y = y.clip(0, depth.shape[0] - 1)
            seen = p @ axis >= depth[y, x] - 0.0015
            field[y[seen], x[seen]] = 1
    footprint = cv2.dilate(field, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return cv2.GaussianBlur(footprint, (0, 0), 3.2)


def view_inputs(config, root, mesh, landmarks):
    pack, hair, floor = map(
        Path, (config["pack"], config["baseline_hair"], config["floor"])
    )
    cams = read(hair / "portrait-cameras.json")
    traces = read(config["pinna"])
    original = rgb(config["original"])
    src_mark = landmarks(original)
    views = []
    for view, filename in VIEWS.items():
        key = "face" if view == "front" else view
        cam = cams[key]
        axis = np.array(cam["toward_camera"], "f4")
        photo = rgb(pack / "normalized" / (view + ".png"))
        control = rgb(root / "geometry-control/overcast" / (filename + ".png"))
        h, w = photo.shape[:2]
        scalp = np.asarray(Image.open(hair / "refs" / (key + "_mask.png")).convert("L"))
        matte = np.asarray(
            Image.open(root / "geometry-control/overcast" / (filename + "-alpha.png"))
            .convert("RGBA")
            .getchannel("A")
        )
        depth = mesh.raster(cam, (0, 0, w, h))[1].astype("f4")
        if view == "back":
            continue  # No exposed facial observations in the posterior view.
        dim = rgb(root / "reflectance-control/overcast" / (filename + ".png"))
        if view in FRONTAL:
            lm, current = landmarks(photo), landmarks(control)
            if lm is None or current is None:
                raise ValueError("Missing facial landmarks on " + view)
            if view == "front":
                aligned, marks, _ = aligned_original(original, src_mark, lm, (h, w))
                iris(root, floor, original, control, src_mark, current)
            mapping = remap_control((h, w), current[:468], lm[:468])
            photo = cv2.remap(photo, *mapping, cv2.INTER_LINEAR)
            scalp = cv2.remap(scalp, *mapping, cv2.INTER_LINEAR)
            if view == "front":
                # Take the original's detail, the normalized image's broad color
                # where the original outfit or framing conceal the bare neck.
                warp = remap_control((h, w), current[:468], marks[:468])
                reference = cv2.remap(aligned, *warp, cv2.INTER_LINEAR)
                hull = np.zeros((h, w), "u1")
                cv2.fillConvexPoly(
                    hull, cv2.convexHull(current[:468].round().astype("i4")), 255
                )
                mix = cv2.GaussianBlur(hull, (0, 0), 8)[..., None].astype("f4") * (
                    0.82 / 255
                )
                photo = np.rint(photo * (1 - mix) + reference * mix).astype("u1")
        elif "photo_jaw" in traces[view]:
            # Ray-track the measured floor contour to the newly fitted neutral.
            from ..likeness_audit.surface import track_polyline

            with np.load(floor / "lookdev/surface.npz") as old:
                start = Mesh(old["xyz"], old["triangles"])
            dst = []
            src = []
            for a, b in (("baseline", "photo"), ("baseline_jaw", "photo_jaw")):
                oldline = np.array(traces[view][a])
                newline = np.array(traces[view][b])

                def sample(line):
                    d = np.r_[
                        0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))
                    ]
                    return np.stack(
                        [np.interp(np.linspace(0, d[-1], 24), d, q) for q in line.T], 1
                    )

                dst.extend(track_polyline(start, mesh.xyz, cam, sample(oldline)))
                src.extend(sample(newline))
            warp = remap_control((h, w), np.array(dst), np.array(src))
            photo = cv2.remap(photo, *warp, cv2.INTER_LINEAR)
            scalp = cv2.remap(scalp, *warp, cv2.INTER_LINEAR)
        # Require a visible donor and a lit surface in the control. A few
        # eroded border pixels keep strands, wall grey and silhouettes out.
        skin = (scalp < 32) & (matte < 24) & np.isfinite(depth)
        # Black whiskers can be achromatic. Reject the actual calibrated grey
        # background, never low saturation on the interior of the face.
        skin &= np.max(abs(photo.astype("i2") - 204), axis=2) > 5
        if view in FRONTAL:
            for polygon in (
                [33, 160, 158, 133, 153, 144],
                [362, 385, 387, 263, 373, 380],
                [78, 13, 308, 14],
            ):
                void = np.zeros((h, w), "u1")
                cv2.fillConvexPoly(
                    void, cv2.convexHull(current[polygon].round().astype("i4")), 255
                )
                skin &= void == 0
        support = np.minimum(
            cv2.distanceTransform(skin.astype("u1"), cv2.DIST_L2, 5) / 9, 1
        )

        def linear(value):
            v = value.astype("f4") / 255
            return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)

        bright = cv2.GaussianBlur(linear(control), (0, 0), 1.4)
        reduced = cv2.GaussianBlur(linear(dim), (0, 0), 1.4)
        # A second matched Cycles frame measures the non-albedo component
        # (glossy, SSS and interreflection). Invert the observed local response.
        slope = np.maximum((bright - reduced) / 0.55, 0.22 * bright + 0.0008)
        scale = np.clip(1 + (linear(photo) - bright) / slope, 0.065, 2.0)
        ratio = np.log(scale) / 2.34
        # Band-limited relief estimate in metres. Independent single-light
        # views do not give absolute photometric-stereo depth.
        grey = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).astype("f4")
        high = grey - cv2.GaussianBlur(grey, (0, 0), 1.65)
        mid = cv2.GaussianBlur(grey, (0, 0), 1.65) - cv2.GaussianBlur(grey, (0, 0), 5)
        height = np.clip((0.8 * high + 1.65 * mid) * 1e-6, -55e-6, 55e-6)
        low = cv2.GaussianBlur(ratio, (0, 0), 2.8)
        follicle = follicle_support(root, cam, depth)
        if follicle.any():
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
            # Recover unobscured skin between measured whiskers. In dense
            # follicles use the nearby photographed skin-to-control ratio.
            clean = cv2.morphologyEx(ratio, cv2.MORPH_CLOSE, kernel)
            clear = support * (1 - follicle) ** 3
            norm = cv2.GaussianBlur(clear, (0, 0), 19)
            adjacent = cv2.GaussianBlur(
                ratio * clear[..., None], (0, 0), 19
            ) / np.maximum(norm[..., None], 0.002)
            target = np.maximum(clean, adjacent)
            lift = np.clip(target - ratio, 0, 0.64)
            ratio += 0.80 * follicle[..., None] * lift
            low = cv2.GaussianBlur(ratio, (0, 0), 2.8)
        views.append((cam, axis, depth, support, low, ratio - low, height))
    return views


def transfer(config, root):
    root = Path(root)
    floor = Path(config["floor"])
    dest = root / "lookdev"
    if root.resolve() == floor.resolve():
        raise ValueError("Use the sibling Stage A pass")
    import OpenEXR

    cv2.setNumThreads(4)
    with np.load(dest / "surface.npz") as g:
        mesh = Mesh(g["xyz"], g["triangles"])
        normals = g["normals"]
        uv = g["uv"]
    marks = Landmarks()
    try:
        views = view_inputs(config, root, mesh, marks)
    finally:
        marks.close()
    flat = uv.reshape(-1, 2)
    atlas = Mesh(
        np.column_stack((flat, np.zeros(len(flat)))),
        np.arange(len(flat)).reshape(-1, 3),
    )
    color = np.array(Image.open(floor / "lookdev/skin-albedo.png").convert("RGBA"))
    h, w = color.shape[:2]
    lid = (
        np.array(
            Image.open(floor / "lookdev/lid-extension.png").convert("L"), dtype="f4"
        )
        / 255
    )
    posed = np.load(root / "poses/blink.npz")["head"]
    with np.load(root / "poses/neutral.npz") as neutral:
        descent = neutral["head"][:, 2] - posed[:, 2]
        mobile = np.zeros(len(mesh.xyz), "f4")
        for eye in ("eyeLeft", "eyeRight"):
            center = neutral[eye].mean(0)
            distance = np.linalg.norm(mesh.xyz - center, axis=1)
            mobile = np.maximum(
                mobile,
                np.clip((0.033 - distance) / 0.009, 0, 1)
                * np.clip((descent - 0.0009) / 0.0021, 0, 1),
            )
    orbital = np.zeros_like(lid)
    relief = np.zeros((h, w), "f4")
    coverage = np.zeros((h, w), "f4")
    shadow = cv2.imread(
        str(Path(config["baseline_hair"]) / "root-shadow.png"), cv2.IMREAD_GRAYSCALE
    )
    shadow = (
        cv2.resize(shadow, (w, h), interpolation=cv2.INTER_LINEAR).astype("f4") / 255
    )
    for y0 in range(0, h, 32):
        rows = min(32, h - y0)
        y, x = np.mgrid[y0 : y0 + rows, :w]
        origin = np.column_stack(
            ((x.ravel() + 0.5) / w, 1 - (y.ravel() + 0.5) / h, np.ones(x.size))
        )
        ids, b, _ = cast(atlas.scene, origin, np.broadcast_to([0, 0, -1], origin.shape))
        pick = np.flatnonzero(ids >= 0)
        faces = mesh.tri[ids[pick]]
        if not len(pick):
            continue
        xyz = np.einsum("ij,ijk->ik", b[pick], mesh.xyz[faces])
        orbital[y0 : y0 + rows].ravel()[pick] = np.sum(b[pick] * mobile[faces], axis=1)
        n = np.einsum("ij,ijk->ik", b[pick], normals[faces])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
        total = np.zeros(len(pick))
        rat = np.zeros((len(pick), 3))
        height = np.zeros(len(pick))
        detail = np.zeros_like(rat)
        fine = np.zeros_like(total)
        for cam, axis, depth, mask, low, high, vh in views:
            px, py = project(cam, xyz).T
            xi = px.round().astype(int).clip(0, depth.shape[1] - 1)
            yi = py.round().astype(int).clip(0, depth.shape[0] - 1)
            valid = (
                (np.abs(xyz @ axis - depth[yi, xi]) < 0.0015)
                * (px >= 0)
                * (py >= 0)
                * (px < depth.shape[1])
                * (py < depth.shape[0])
            )
            cosine = np.maximum(n @ axis, 0)
            weight = valid * cosine**3 * mask[yi, xi]
            sharp = weight * cosine**9
            total += weight
            rat += weight[:, None] * low[yi, xi]
            fine += sharp
            detail += sharp[:, None] * high[yi, xi]
            height += sharp * vh[yi, xi]
        denom = np.maximum(0.012, total)
        measured = rat / denom[:, None] + detail / np.maximum(0.002, fine[:, None])
        chunk = color[y0 : y0 + rows].reshape(-1, 4)
        scalp = shadow[y0 : y0 + rows].ravel()[pick]
        # The authored follicle UV support restricts the cap to the growing
        # scalp. Its soft boundary is independent of the hanging hair matte.
        cap = np.exp(-1.6 * scalp)
        chunk[pick, :3] = (
            np.rint(chunk[pick, :3] * np.exp(measured) * cap[:, None])
            .clip(0, 255)
            .astype("u1")
        )
        relief[y0 : y0 + rows].ravel()[pick] = height / np.maximum(0.002, fine)
        coverage[y0 : y0 + rows].ravel()[pick] = np.minimum(total, 1)
    # An open photograph has no observation of the closed lid dome. A dark
    # lash or scleral edge projected there stretches into a line at closure.
    # Retain the qualified clean fill and calibrate its exposure from adjacent
    # photographed tissue on the same UV island.
    Image.fromarray(color).save(dest / "skin-albedo.png")
    recovery = orbital * np.maximum(lid, orbital)
    base = np.asarray(Image.open(floor / "lookdev/skin-albedo.png").convert("RGBA"))
    count, zones, stats, _ = cv2.connectedComponentsWithStats(
        (recovery > 0.01).astype("u1")
    )
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if area < 4:
            continue
        box = np.s_[
            max(0, y - 20) : min(h, y + bh + 20), max(0, x - 20) : min(w, x + bw + 20)
        ]
        region = zones[box] == i
        ring = (
            cv2.dilate(region.astype("u1"), np.ones((25, 25), "u1")).astype(bool)
            & ~region
            & (coverage[box] > 0.12)
        )
        source = base[box][..., :3]
        mapped = color[box][..., :3]
        ratio = (
            np.median(
                (mapped[ring].astype(float) + 1) / (source[ring].astype(float) + 1),
                axis=0,
            ).clip(0.70, 1.20)
            if ring.sum() > 8
            else np.ones(3)
        )
        alpha = np.clip(2 * recovery[box], 0, 1) * region
        mapped[:] = (
            np.rint(mapped * (1 - alpha[..., None]) + source * ratio * alpha[..., None])
            .clip(0, 255)
            .astype("u1")
        )
        relief[box] *= 1 - alpha
    Image.fromarray(color).save(dest / "lid-unfolded.png")
    OpenEXR.File({}, {"Y": relief}).write(str(dest / "photo-height-m.exr"))
    # Bound differences to supported chart interiors to avoid UV-seam slopes.
    support = cv2.erode(coverage, np.ones((3, 3), "u1"))
    gy, gx = np.gradient(relief)
    # Projected head texel footprint; infer mean object-space metric UV scale
    # from visible skin triangle surface area and its atlas area.
    p = mesh.xyz[mesh.tri]
    obj = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    a = uv[:, 1] - uv[:, 0]
    bb = uv[:, 2] - uv[:, 0]
    area = np.abs(a[:, 0] * bb[:, 1] - a[:, 1] * bb[:, 0])
    texel = np.sqrt(obj.sum() / area.sum()) / w
    high = np.stack((-gx / texel, gy / texel, np.ones_like(gx)), 2)
    high[..., :2] *= support[..., None]
    high /= np.linalg.norm(high, axis=2, keepdims=True)
    Image.fromarray(np.rint((high * 0.5 + 0.5) * 255).astype("u1")).save(
        dest / "photo-normal.png"
    )
    cavity = np.array(Image.open(floor / "lookdev/pore-cavity.png").convert("L"))
    if cavity.shape != (h, w):
        cavity = cv2.resize(cavity, (w, h), interpolation=cv2.INTER_LINEAR)
    Image.fromarray(
        np.rint(cavity * (1 - np.clip(-relief / 0.00035, 0, 0.16) * support)).astype(
            "u1"
        )
    ).save(dest / "pore-cavity.png")
    save(
        dest / "photo-transfer.json",
        dict(
            source_grid_px=list(views[0][2].shape[::-1]),
            observed_uv_texels=int((coverage > 0.055).sum()),
            atlas=[w, h],
            displacement="band-limited inferred relief (metres), CV_32F",
            height_range_m=[float(relief.min()), float(relief.max())],
            physical_texel_m=float(texel),
            scalp_root_map="root-shadow.png",
            views=list(VIEWS)[:-1],
        ),
    )

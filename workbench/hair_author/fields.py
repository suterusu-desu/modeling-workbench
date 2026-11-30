"""Measured image fields, coverage and authoring evidence for the fitted scalp."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from .cameras import (
    AUX,
    FIT,
    HELD,
    hair_mask,
    head_window,
    load_photo,
    project,
    register,
    validation_camera,
)


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def orientation_field(rgb, mask, head_width):
    """Axial hair tangent (native x-right/y-down radians), multiscale structure tensor."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    sw = np.zeros(grey.shape, "f4")
    cx = sw.copy()
    sy = sw.copy()
    for frac in (0.0018, 0.004, 0.009):
        s = max(0.58, frac * head_width)
        smooth = cv2.GaussianBlur(grey, (0, 0), s)
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) * s
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) * s
        xx, yy, xy = [
            cv2.GaussianBlur(t, (0, 0), 2 * s) for t in (gx * gx, gy * gy, gx * gy)
        ]
        xx_yy = xx - yy
        xy2 = 2 * xy
        anis = np.hypot(xx_yy, xy2)
        strength = xx + yy
        reliable = anis / (strength + 1e-9)
        local = np.clip(strength / max(np.quantile(strength[mask], 0.58), 1e-8), 0, 1)
        w = reliable * local
        cx -= w * xx_yy / (anis + 1e-9)
        sy -= w * xy2 / (anis + 1e-9)
        sw += w
    orient = (0.5 * np.arctan2(sy, cx)) % np.pi
    confidence = np.hypot(sy, cx) / 3
    return np.where(mask, orient, 0).astype("f4"), np.where(mask, confidence, 0).astype(
        "f4"
    )


def gabor_field(rgb, mask, head_width):
    """Quadrature energy of six oriented band-pass filters in native photo pixels."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f4") / 255
    wavelength = max(3.0, head_width * 0.005)
    sigma = wavelength * 0.72
    size = 2 * int(np.ceil(3 * sigma)) + 1
    x = np.zeros_like(grey)
    y = x.copy()
    energy = x.copy()
    for theta in np.arange(6) * np.pi / 6:
        mag = np.zeros_like(grey)
        for phase in (0, np.pi / 2):
            kernel = cv2.getGaborKernel(
                (size, size), sigma, theta, wavelength, 0.55, phase, cv2.CV_32F
            )
            kernel -= kernel.mean()
            kernel /= max(np.linalg.norm(kernel), 1e-8)
            mag += cv2.filter2D(grey, -1, kernel) ** 2
        # The Gabor wavevector is perpendicular to the shaft.
        x -= mag * np.cos(2 * theta)
        y -= mag * np.sin(2 * theta)
        energy += mag
    x, y, energy = [cv2.GaussianBlur(a, (0, 0), sigma) for a in (x, y, energy)]
    confidence = np.hypot(x, y) / np.maximum(energy, 1e-8)
    confidence *= np.minimum(1, energy / max(np.quantile(energy[mask], 0.55), 1e-8))
    return np.where(mask, np.arctan2(y, x) * 0.5 % np.pi, 0).astype("f4"), np.where(
        mask, confidence, 0
    ).astype("f4")


def visualize_field(rgb, mask, angle, conf, window):
    x0, y0, x1, y1 = window["box"]
    source = rgb[y0:y1, x0:x1]
    m = mask[y0:y1, x0:x1]
    field = source.copy()
    field[m] = 0.53 * field[m]
    lines = cv2.findContours(
        m.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    cv2.drawContours(field, lines, -1, (67, 219, 172), 1, cv2.LINE_AA)
    step = max(4, round(window["width"] * 0.021))
    for y in range(step // 2, field.shape[0], step):
        for x in range(step // 2, field.shape[1], step):
            c = conf[y0 + y, x0 + x]
            if c < 0.13:
                continue
            theta = angle[y0 + y, x0 + x]
            vec = np.array([np.cos(theta), np.sin(theta)]) * (0.38 * step)
            color = (int(90 + 125 * c), int(158 + 83 * c), 245)
            cv2.line(
                field,
                tuple(np.int32(np.array([x, y]) - vec)),
                tuple(np.int32(np.array([x, y]) + vec)),
                color,
                max(1, round(step / 10)),
                cv2.LINE_AA,
            )
    return Image.fromarray(np.concatenate([source, field], axis=1))


def reference_fields(folder, views):
    folder = Path(folder)
    rs = folder / "refs"
    rs.mkdir(exist_ok=True)
    sources = json.loads((folder / "case.json").read_text())["references"]
    geometry = np.load(folder / "geometry.npz")
    cameras = {}
    for stem in views:
        rgb = load_photo(sources[stem])
        fg, window = head_window(rgb)
        mask = hair_mask(rgb, fg, window)
        if stem in HELD:
            training = json.loads((folder / "cameras.json").read_text())
            camera = validation_camera(rgb, fg, window, geometry["xyz"], stem, training)
        else:
            camera = register(
                rgb, fg, window, geometry["xyz"], geometry["hair_xyz"], stem
            )
        mat, conf = orientation_field(rgb, mask, window["width"])
        np.save(rs / (stem + "_orientation.npy"), mat)
        np.save(rs / (stem + "_confidence.npy"), conf)
        Image.fromarray(mask.astype("u1") * 255).save(rs / (stem + "_mask.png"))
        camera["mask_pixels"] = int(mask.sum())
        camera["role"] = (
            "held-out validation"
            if stem in HELD
            else "auxiliary"
            if stem in AUX
            else "fit"
        )
        cameras[stem] = camera
        if stem in FIT:
            visualize_field(rgb, mask, mat, conf, window).save(
                folder
                / ("ref-orientation-" + ("front" if stem == "face" else stem) + ".png")
            )
    save_json(
        folder / ("cameras-heldout.json" if tuple(views) == HELD else "cameras.json"),
        cameras,
    )
    return cameras


def parting_ridge(folder):
    """Trace a smooth crown-to-fringe divergence ridge in the close frontal photograph.

    The ridge path moves through reference-defined orientation and highlight structure.
    Only the anterior section is observable from the face. Continue this streamline on
    the measured scalp crest, with its small lateral displacement carried from the photograph.
    """
    folder = Path(folder)
    cams = json.loads((folder / "cameras.json").read_text())
    cam = cams["face"]
    g = np.load(folder / "geometry.npz")
    xyz = g["xyz"]
    hxyz = g["hair_xyz"]
    ang = np.load(folder / "refs/face_orientation.npy")
    conf = np.load(folder / "refs/face_confidence.npy")
    mask = np.asarray(Image.open(folder / "refs/face_mask.png")) > 0
    refs = json.loads((folder / "case.json").read_text())["references"]
    rgb = load_photo(refs["face"])
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
    c = cam["head_window"]
    width = c["width"]
    t = c["top"]
    mid = c["center"]
    x0, x1 = map(int, (mid - 0.245 * width, mid + 0.245 * width))
    y0 = int(t + 0.075 * width)
    y1 = int(t + 0.46 * width)
    # A part ends where the exposed scalp joins the forehead. Fix that endpoint
    # from the first sustained warm-skin column, avoiding unrelated forelock valleys.
    warm = (
        rgb[:, :, 0].astype(float) - rgb[:, :, 2].astype(float)
        > np.maximum(11, 0.13 * grey)
    ) & (grey > 28)
    skin = cv2.GaussianBlur(warm.astype("f4"), (0, 0), max(1, width * 0.005))
    connected = ndimage.uniform_filter1d(
        skin, size=max(3, round(width * 0.032)), axis=0
    )
    column = np.argmax(connected[y0:y1, x0:x1] > 0.77, axis=0)
    valid_column = column > 0
    if not valid_column.any():
        raise ValueError("No forehead junction to anchor the parting ridge")
    baseline = ndimage.median_filter(
        np.where(valid_column, column, y1 - y0).astype(float),
        size=max(3, round(width * 0.015)),
    )
    end_index = int(np.argmin(baseline))
    junction_y = y0 + int(baseline[end_index])
    y1 = junction_y + 1
    flap = mask[y0:y1, x0:x1]
    width_px = max(3, int(width * 0.017))
    # Mirrored flow directions across a part diverge. Axial-code distance is
    # unaffected by 180-degree sign changes. Normalize photometric evidence locally.
    C = np.cos(2 * ang) * conf
    S = np.sin(2 * ang) * conf
    cs = [
        ndimage.gaussian_filter(v.astype("f4"), max(1, width * 0.012)) for v in (C, S)
    ]
    div = np.hypot(*[np.roll(v, width_px, 1) - np.roll(v, -width_px, 1) for v in cs])
    bright = np.clip(
        (grey - ndimage.gaussian_filter(grey, max(2, width * 0.03))) / 45, -1, 1
    )
    darkness_delta = np.clip(
        (ndimage.gaussian_filter(grey, max(1, width * 0.035)) - grey) / 32, -1, 1
    )
    score = (div + 0.11 * bright + 0.14 * darkness_delta)[y0:y1, x0:x1]
    xx = np.linspace(-1, 1, score.shape[1])
    score -= 0.18 * xx[None, :] ** 2
    score -= 0.9 * (~flap)
    start_score = ndimage.gaussian_filter1d(
        score[: max(2, len(score) // 3)].mean(0), width * 0.013
    )
    start_idx = np.argmax(
        start_score - 0.15 * ((np.arange(len(xx)) - end_index) / (0.14 * width)) ** 2
    )
    trend = np.linspace(start_idx, end_index, len(score))
    score -= (
        0.11 * ((np.arange(len(xx))[None, :] - trend[:, None]) / (width * 0.028)) ** 2
    )
    # Optimize the anterior ridge continuously with a bounded slope; low confidence
    # endpoints are cut at the observed transition from hair to forehead.
    data = score.copy()
    prev = np.zeros(data.shape, np.int8)
    steps = np.arange(-2, 3)
    for y in range(1, len(data)):
        choices = np.stack([np.roll(data[y - 1], k) - 0.035 * abs(k) for k in steps])
        choice = choices.argmax(0)
        prev[y] = steps[choice]
        data[y] += choices.max(0)
    k = end_index
    path = []
    for j in range(len(data) - 1, -1, -1):
        path.append((x0 + k, y0 + j))
        k = int(np.clip(k - int(prev[j, k]), 0, data.shape[1] - 1))
    path = np.array(path[::-1])
    if len(path) < 10:
        raise ValueError("No connected anterior part boundary in photograph")

    # Transfer the measured anterior image trace onto the actual scalp using
    # the first volume intersection, followed by nearest-triangle projection.
    from embreex.mesh_construction import TriangleMesh
    from embreex.rtcore_scene import EmbreeScene

    from workbench.skin_transfer import cast
    from workbench.strand_binding import Surface

    P = np.asarray(cam["projection"])
    toward = np.asarray(cam["toward_camera"])
    origin = (path - P[:, 3]) @ np.linalg.pinv(P[:, :3]).T + toward
    scene = EmbreeScene()
    _volume_mesh = TriangleMesh(scene, hxyz, g["hair_tri"])
    hit, _, dist = cast(scene, origin, np.broadcast_to(-toward, origin.shape))
    ok = hit >= 0
    if ok.sum() < 10:
        raise ValueError("Anterior parting trace misses registered volume")
    observed = origin[ok] - dist[ok, None] * toward
    scalp = Surface(xyz, g["triangles"])
    _, anterior, _ = scalp.nearest(observed)
    zc = np.quantile(xyz[:, 2], 0.99)
    # The path can extend onto anterior hairline wisps; stop where the surface has
    # turned towards the forehead. Perturbations are smoothed in spatial order.
    anterior = anterior[anterior[:, 2] > zc - 0.045]
    # The volume has small lock protrusions. Fit a continuous low-order trend
    # along the ridge before snapping its stations back to the true native scalp.
    t = np.linspace(-1, 1, len(anterior))
    coeff = np.polynomial.polynomial.polyfit(t, anterior, min(3, len(anterior) - 1))
    ant = np.polynomial.polynomial.polyval(np.linspace(-1, 1, 13), coeff).T
    mid_y = float(np.median(ant[:, 1]))
    end = ant[0]
    rear_x = np.quantile(hxyz[:, 0], 0.18)
    xs = np.linspace(rear_x, end[0], 13)[:-1]
    lateral = end[1] * np.linspace(0.65, 1, len(xs))
    post = []
    for x, y in zip(xs, lateral):
        d = ((xyz[:, 0] - x) / 0.012) ** 2 + ((xyz[:, 1] - y) / 0.012) ** 2
        subset = xyz[np.argsort(d)[: max(12, len(xyz) // 1400)]]
        post.append([x, y, subset[:, 2].max()])
    host, roots, bc = scalp.nearest(np.vstack([post, ant]))
    if not np.allclose(
        (xyz[g["triangles"][host]] * bc[:, :, None]).sum(1), roots, atol=1e-7
    ):
        raise ValueError("Part ridge is not on its native triangles")
    data = {
        "points_m": roots.tolist(),
        "source_image": "face",
        "source_pixels": path[:: max(1, len(path) // 32)].tolist(),
        "measured_stations": list(range(len(post), len(roots))),
        "lateral_sagittal_offset_mm": mid_y * 1000,
        "root_host": host.tolist(),
        "root_barycentrics": bc.tolist(),
        "provenance": "Photographic anterior axial-orientation ridge projected through the original hair exterior onto the scalp. Rear continuation follows the registered skull crest. The observed ridge does not subtract hair density.",
    }
    save_json(folder / "parting.json", data)
    overlay = rgb.copy()
    cv2.polylines(overlay, [path.astype("i4")], False, (30, 240, 207), 3, cv2.LINE_AA)
    displayed = project(roots, cam).astype("i4")
    cv2.polylines(
        overlay, [displayed[len(post) :]], False, (255, 178, 65), 2, cv2.LINE_AA
    )
    box = cam["head_window"]["box"]
    Image.fromarray(overlay).crop(tuple(box)).save(folder / "parting-trace-front.png")
    return data


def ingest_fields(folder):
    from . import appearance, density

    folder = Path(folder)
    reference_fields(folder, FIT + AUX)
    parting_ridge(folder)
    density.bake(folder)
    appearance.calibrate(folder)


def validation_fields(folder):
    from . import density

    folder = Path(folder)
    if not (folder / "fit-report.json").is_file():
        raise ValueError(
            "Fit and freeze training geometry before reading validation photos"
        )
    cameras = reference_fields(folder, HELD)
    density.overlays(folder, heldout=True)
    return cameras

"""Visible head landmarks from flat-studio PNGs; rear occlusion stays explicit."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

CENTER_KEYS = (
    "crown",
    "brow",
    "pupils",
    "nose_base",
    "lip_seam",
    "chin",
    "ear_top",
    "ear_bottom",
    "neck_cut",
)
PAIRS = {
    "brow": ("brow_left", "brow_right"),
    "pupils": ("pupil_left", "pupil_right"),
    "ear_top": ("ear_top_left", "ear_top_right"),
    "ear_bottom": ("ear_bottom_left", "ear_bottom_right"),
}
ALL_KEYS = (
    set(CENTER_KEYS)
    | {v for pair in PAIRS.values() for v in pair}
    | {"nose_tip", "nape"}
)
FACIAL = {
    "brow",
    "pupils",
    "nose_tip",
    "nose_base",
    "lip_seam",
    "chin",
    "brow_left",
    "brow_right",
    "pupil_left",
    "pupil_right",
}


def matte(rgb, *, multiple=False):
    """Recover the contiguous foreground from its sampled neutral backdrop, including flyaways."""
    h, w = rgb.shape[:2]
    # Estimate smooth illumination on the neutral backdrop. Obvious non-background
    # pixels on a side strip (e.g. neck reaching the frame) do not enter the fit.
    step = max(1, min(w, h) // 75)
    g = rgb[::step, ::step].astype(float)
    yy, xx = np.indices(g.shape[:2])
    edge = (
        (yy < max(2, len(g) * 0.045))
        | (xx < g.shape[1] * 0.045)
        | (xx >= g.shape[1] * 0.955)
    )
    median = np.median(g[edge], axis=0)
    good = edge & (np.max(abs(g - median), axis=2) < 20)
    if good.sum() < 8:
        raise ValueError("Unable to measure a neutral photographic backdrop")
    design = np.column_stack(
        [np.ones(good.sum()), xx[good] * step / (w - 1), yy[good] * step / (h - 1)]
    )
    c = np.linalg.lstsq(design, g[good], rcond=None)[0]
    y = np.arange(h)[:, None, None] / max(1, h - 1)
    x = np.arange(w)[None, :, None] / max(1, w - 1)
    bg = (c[0] + x * c[1] + y * c[2]).astype("f4")
    delta = np.max(abs(rgb.astype("f4") - bg), axis=2)
    seed = (delta > 10).astype("u1")
    n, ids, stats, _ = cv2.connectedComponentsWithStats(seed, 8)
    if n < 2:
        raise ValueError("Foreground absent")
    comp = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    if multiple:
        selected = (
            np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= max(12, int(w * h * 0.00010)))
            + 1
        )
        core = np.isin(ids, selected).astype("u1")
    else:
        core = (ids == comp).astype("u1")
    if core.sum() < w * h * (0.0008 if multiple else 0.035):
        raise ValueError("Incomplete measurable foreground")
    reach = max(1, round(min(w, h) * 0.00125))
    padding = cv2.dilate(
        core,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1)),
    ).astype(bool)
    alpha = np.where(padding, np.clip((delta - 3.0) / 12.0, 0, 1), 0)
    # Keep all interior skin of the principal subject (including gray sclera).
    inner = core
    if not multiple:
        contours, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        inner = np.zeros_like(core)
        cv2.drawContours(inner, contours, -1, 1, cv2.FILLED)
    inner = cv2.erode(inner, np.ones((3, 3), "u1")).astype(bool)
    alpha[inner] = 1
    corrected = np.clip(rgb + (204 - bg) * (1 - alpha[..., None]), 0, 255)
    corrected[alpha <= 0] = 204
    return np.rint(corrected).astype("u1"), alpha >= 0.5


def extent(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("No measurable foreground")
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def geometry(mask):
    x0, y0, x1, y1 = extent(mask)
    ys = np.arange(y0, y1 + 1)
    wid = mask.shape[1]
    left = np.where(mask.any(1), np.argmax(mask, axis=1), wid)
    right = np.where(mask.any(1), wid - 1 - np.argmax(mask[:, ::-1], axis=1), 0)
    return x0, y0, x1, y1, ys, left, right


def _band(gray, xrange, yrange, radius, mode="dark"):
    """Peak coherent native-pixel contrast and location inside a bounded feature window."""
    h, w = gray.shape
    x0, x1 = np.clip(np.rint(xrange).astype(int), 0, w - 1)
    y0, y1 = np.clip(np.rint(yrange).astype(int), 0, h - 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    r = max(2.0, radius)
    bg = cv2.GaussianBlur(gray, (0, 0), max(2.0, r * 0.75))
    if mode == "dark":
        evidence = bg - gray
    else:
        evidence = abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)) * 0.125
    section = evidence[y0 : y1 + 1, x0 : x1 + 1]
    # Ridges must span adjacent pixels. Single pores cannot win a landmark.
    score = cv2.blur(
        section, (max(2, int(section.shape[1] * 0.36)), max(1, int(r * 0.13)))
    )
    yi, xi = np.unravel_index(score.argmax(), score.shape)
    if score[yi, xi] < 2.1:
        return None
    return [float(x0 + xi), float(y0 + yi)]


def _front(gray, box):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    p = {}
    for tag, xa, xb in (("left", 0.20, 0.46), ("right", 0.54, 0.80)):
        xr = (x0 + w * xa, x0 + w * xb)
        b = _band(gray, xr, (y0 + 0.31 * h, y0 + 0.50 * h), h * 0.026)
        if b is None:
            continue
        p["brow_" + tag] = b
        # Iris is a compact dark terminal below the horizontally extended brow.
        xo = (x0 + w * (xa + 0.04), x0 + w * (xb - 0.035))
        q = _band(gray, xo, (b[1] + 0.025 * h, b[1] + 0.100 * h), h * 0.018)
        if q:
            p["pupil_" + tag] = q
    means(p)
    if "pupils" not in p:
        return p
    ey = p["pupils"][1]
    nose = []
    for xa, xb in ((0.40, 0.495), (0.505, 0.60)):
        nosepart = _band(
            gray,
            (x0 + w * xa, x0 + w * xb),
            (ey + 0.105 * h, ey + 0.224 * h),
            h * 0.028,
        )
        if nosepart:
            nose.append(nosepart)
    if nose:
        nasal = np.mean(nose, axis=0).tolist()
        p["nose_base"] = nasal
        lip = _band(
            gray,
            (x0 + 0.415 * w, x0 + 0.585 * w),
            (nasal[1] + 0.047 * h, nasal[1] + 0.150 * h),
            h * 0.019,
        )
        if lip:
            p["lip_seam"] = lip
            chin = _band(
                gray,
                (x0 + 0.47 * w, x0 + 0.53 * w),
                (lip[1] + 0.09 * h, lip[1] + 0.24 * h),
                h * 0.023,
                "edge",
            )
            if chin:
                p["chin"] = chin
    return p


def _profile(gray, mask, view):
    x0, y0, x1, y1, ys, left, right = geometry(mask)
    w, h = x1 - x0, y1 - y0
    facing_left = view == "left"
    contour = left if facing_left else mask.shape[1] - 1 - right
    edge = gaussian_filter1d(contour[ys].astype(float), max(1.0, h * 0.003))

    def oriented_x(x):
        return float(x if facing_left else mask.shape[1] - 1 - x)

    def extrema(y_a, y_b, curve, maximize=False):
        ids = np.flatnonzero((ys >= y_a) & (ys <= y_b))
        return int(ids[np.argmax(curve[ids]) if maximize else np.argmin(curve[ids])])

    tip = extrema(y0 + 0.40 * h, y0 + 0.68 * h, edge)
    # The subnasale is the inner turn immediately below the projecting nose.
    tipy = ys[tip]
    nose = extrema(tipy + 0.012 * h, tipy + 0.069 * h, np.gradient(edge), True)
    p = {
        "nose_tip": [oriented_x(edge[tip]), float(tipy)],
        "nose_base": [oriented_x(edge[nose]), float(ys[nose])],
    }

    def rect(near, far, y):
        d = edge[np.flatnonzero(ys == int(np.clip(y, y0, y1)))[0]]
        return sorted([oriented_x(d + near * w), oriented_x(d + far * w)])

    eyeheight = tipy - 0.16 * h
    b = _band(
        gray, rect(0, 0.21, eyeheight), (tipy - 0.264 * h, tipy - 0.16 * h), h * 0.025
    )
    if b:
        p["brow"] = b
        q = _band(
            gray,
            rect(0.005, 0.14, b[1] + 0.045 * h),
            (b[1] + 0.018 * h, b[1] + 0.088 * h),
            h * 0.018,
        )
        if q:
            p["pupils"] = q
    lipheight = ys[nose] + 0.09 * h
    l = _band(
        gray,
        rect(0.005, 0.1, lipheight),
        (ys[nose] + 0.044 * h, ys[nose] + 0.138 * h),
        h * 0.018,
    )
    if l:
        p["lip_seam"] = l
        i = extrema(l[1] + 0.085 * h, l[1] + 0.235 * h, np.gradient(edge), True)
        p["chin"] = [oriented_x(edge[i]), float(ys[i])]
    return p


def _pinna(rgb, box, view):
    """Use a skin-colored raised pinna contour surrounding an observed dark ear canal."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if view in ("left", "right"):
        zones = [("", (0.45, 0.84) if view == "left" else (0.16, 0.55))]
    elif view == "front":
        zones = [("_left", (0, 0.22)), ("_right", (0.78, 1.0))]
    else:
        zones = (
            [("_right", (0.69, 0.97))]
            if view == "front-left"
            else [("_left", (0.03, 0.31))]
        )
    found = {}
    for suffix, (xa, xb) in zones:
        x = int(x0 + xa * w)
        y = int(y0 + 0.28 * h)
        patch = rgb[y : int(y0 + 0.74 * h), x : int(x0 + xb * w)]
        if min(patch.shape[:2]) < 8:
            continue
        g = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        smooth = cv2.GaussianBlur(g, (0, 0), max(0.7, h * 0.0014))
        contours, _ = cv2.findContours(
            cv2.Canny(smooth, 22, 59), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        candidates = []
        for outline in contours:
            px, py, pw, ph = cv2.boundingRect(outline)
            if not (
                w * 0.035 < pw < w * 0.28
                and h * 0.14 < ph < h * 0.32
                and 0.22 < pw / ph < 0.89
            ):
                continue
            if px == 0 or py == 0 or px + pw >= g.shape[1] or py + ph >= g.shape[0]:
                continue
            a = patch[py : py + ph, px : px + pw].astype(float)
            skin = (a[:, :, 0] - a[:, :, 2] > 14) & (a[:, :, 0] > 65)
            if skin.mean() < 0.65:
                continue
            core = g[py + ph // 3 : py + 3 * ph // 4, px + pw // 4 : px + 3 * pw // 4]
            contrast = np.median(g[py : py + ph, px : px + pw]) - np.quantile(
                core, 0.08
            )
            if contrast < 18:
                continue
            line = outline[:, 0]
            hi = line[line[:, 1] == line[:, 1].min()].mean(0) + [x, y]
            lo = line[line[:, 1] == line[:, 1].max()].mean(0) + [x, y]
            candidates.append((contrast * ph, hi.tolist(), lo.tolist()))
        if candidates:
            _, top, bottom = max(candidates, key=lambda item: item[0])
            found["ear_top" + suffix] = top
            found["ear_bottom" + suffix] = bottom
    means(found)
    return found


def means(p):
    for key, pair in PAIRS.items():
        im = [p[n] for n in pair if n in p]
        if im:
            p[key] = np.mean(im, axis=0).tolist()


def detect(rgb, mask, view):
    x0, y0, x1, y1, ys, left, right = geometry(mask)
    w, h = x1 - x0, y1 - y0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f4")
    points = {}
    if view == "front" or view.startswith("front-"):
        points.update(_front(gray, (x0, y0, x1, y1)))
    elif view in ("left", "right"):
        points.update(_profile(gray, mask, view))
    if view != "back":
        points.update(_pinna(rgb, (x0, y0, x1, y1), view))
    points["crown"] = [float(np.flatnonzero(mask[y0]).mean()), float(y0)]
    points["neck_cut"] = [float(np.flatnonzero(mask[y1]).mean()), float(y1)]
    # Back ears can form visible silhouette lobes. Accept a measurable lateral
    # protrusion only. Hair often completely hides the anatomical helix.
    if view == "back":
        for name, side in (("left", left), ("right", right)):
            out = (-side if name == "left" else side)[ys].astype(float)
            narrow = gaussian_filter1d(out, max(1, h * 0.006))
            lobe = narrow - gaussian_filter1d(out, max(2, h * 0.045))
            win = (ys > y0 + 0.32 * h) & (ys < y0 + 0.75 * h)
            i = np.argmax(np.where(win, lobe, -np.inf))
            if lobe[i] > 0.018 * w:
                contiguous = (lobe > max(0.002 * w, lobe[i] * 0.15)) & win
                prev = np.flatnonzero(~contiguous[:i])
                aft = np.flatnonzero(~contiguous[i:])
                begin = prev[-1] + 1 if len(prev) else i
                end = i + aft[0] - 1 if len(aft) else i
                if end - begin > 0.025 * h:
                    points["ear_top_" + name] = [
                        float(side[ys[begin]]),
                        float(ys[begin]),
                    ]
                    points["ear_bottom_" + name] = [
                        float(side[ys[end]]),
                        float(ys[end]),
                    ]
        means(points)
    return points

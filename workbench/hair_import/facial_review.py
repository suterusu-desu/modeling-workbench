"""Four native-sheet cameras, linked detail crops and visible beard coverage on the jaw."""

import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops
from scipy.spatial import cKDTree

from .facial_trim import donor_xy
from .review import opaque, row


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def stations(trace):
    line = np.asarray(trace, float)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1))]
    samples = np.arange(0, distance[-1] + 0.1, 4)
    return samples, np.stack(
        [np.interp(samples, distance, line[:, i]) for i in range(3)], axis=1
    )


def corridor(alpha, centers, radii):
    values = []
    h, w = alpha.shape
    for (x, y), r in zip(centers, radii, strict=True):
        radius = max(2, 0.8 * r)
        x0, y0 = np.maximum(0, np.floor([x - radius, y - radius])).astype(int)
        x1, y1 = np.minimum([w, h], np.ceil([x + radius + 1, y + radius + 1])).astype(
            int
        )
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disk = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
        values.append(float(alpha[y0:y1, x0:x1][disk].mean()) if disk.any() else 0.0)
    return np.array(values)


def sparse_length(distance, coverage, threshold=0.04):
    if len(distance) < 2:
        return 0.0
    low = coverage < threshold
    gaps = np.diff(np.flatnonzero(np.r_[True, low[1:] != low[:-1], True]))
    lengths = gaps[::2] if low[0] else gaps[1::2]
    return float(lengths.max(initial=0) * np.median(np.diff(distance)))


def jaw_audit(path, cfg):
    root = path.parent
    traces = read(root / "photographic-traces.json")
    reference = read(Path(cfg["reference"]) / "epipolar-audit.json")
    result = {}
    for view in ("right", "left"):
        side = np.asarray(traces[view]["side"], float)
        jaw = np.asarray(traces[view]["jaw"], float)
        # Start at the preauricular sideburn and follow the turn into the mandible.
        enter = np.argmin(np.linalg.norm(jaw[:, :2] - side[-1, :2], axis=1))
        distance, line = stations(np.vstack([side[1:], jaw[enter + 1 :]]))
        px = cfg["sensor_px"]
        yy, xx = np.mgrid[:px, :px]
        direct = np.c_[xx.ravel(), yy.ravel()]
        reg = reference["views"][view]
        aligned = direct * reg["uniform_scale"] + reg["translation_xy"]
        with np.load(Path(cfg["face"]) / "fields" / (view + ".npz")) as z:
            photo = donor_xy(aligned, reg, z["correspondence"])
        native = direct[cKDTree(photo).query(line[:, :2])[1]]
        result[view] = {}
        for name in (cfg["baseline"], cfg["winner"]):
            with Image.open(root / name / "ear-matte" / (view + ".png")) as m:
                alpha = np.asarray(m.getchannel("A"), "f4") / 255
            values = corridor(alpha, native, line[:, 2])
            result[view][name] = {
                "minimum_mean_alpha": float(values.min()),
                "median_mean_alpha": float(np.median(values)),
                "longest_below_4pct_px": sparse_length(distance, values),
                "station_mean_alpha": np.round(values, 4).tolist(),
                "station_spacing_photo_px": 4,
                "station_count": len(line),
            }
    return result


def publish(path):
    path = Path(path)
    root = path.parent
    cfg = read(path)
    photos = Path(cfg["face"]) / "sheet-inspection"
    before, stock, winner = cfg["baseline"], cfg["stock"], cfg["winner"]
    reopen = read(root / "reopen.json")
    trim = read(root / "trim/trim.json")
    out = root / "plates"
    out.mkdir(exist_ok=True)
    jaws = jaw_audit(path, cfg)
    regions = {}
    chin = {}
    calibration = read(Path(cfg["reference"]) / "epipolar-audit.json")
    floor = read(Path(cfg["floor"]) / "landmark-residuals.json")
    for view in cfg["views"]:
        sources = [opaque(photos / (view + ".png"))] + [
            opaque(root / n / "portraits" / (view + ".png"))
            for n in (before, winner, stock)
        ]
        ref, old, new, native = sources
        reg = calibration["views"][view]
        offset = np.asarray(reg["translation_xy"])
        scale = reg["uniform_scale"]
        cx, cy = (np.asarray(reg["normalized_xy"]["chin"]) - offset) / scale
        chin[view] = {
            "photograph_landmark_y": float(cy),
            "signed_head_landmark_y": float(
                (
                    floor[view]["stations"]["chin"]["render_xy"][1]
                    + calibration["clean_origin_px"][1]
                    - offset[1]
                )
                / scale
            ),
        }
        for label, variant in (("before", before), ("repaired", winner)):
            with Image.open(root / variant / "matte" / (view + ".png")) as m:
                alpha = np.asarray(m.getchannel("A"), float) / 255
            x, y = round(cx), round(cy)
            ends = []
            for column in range(x - 4, x + 5):
                covered = np.flatnonzero(alpha[y - 20 : y + 25, column] >= 0.15)
                if len(covered):
                    ends.append(y - 20 + covered[-1])
            if ends:
                chin[view][label + "_median_beard_edge_y"] = float(np.median(ends))
        row(
            [ref, old, new],
            ["roll-02 original", "Previous facial groom", "Fitted UE facial groom"],
        ).save(out / (view + ".png"))
        row(
            [ref, native, new],
            [
                "roll-02 original",
                "Stock Short Full beard and moustache",
                "Trimmed and layered",
            ],
        ).save(out / (view + "-stock.png"))
        diffs = [ImageChops.difference(ref, img) for img in (old, new)]
        row(diffs, ["Previous |RGB difference|", "Repaired |RGB difference|"]).save(
            out / (view + "-diff.png")
        )
        regions[view] = {}
        with np.load(root / "trim" / (view + "-zones.npz")) as labels:
            for name in ("side", "jaw", "chin", "soul", "must"):
                central = labels[name] > 0.60
                regions[view][name] = {
                    key: round(float(np.asarray(im)[central].mean()), 3)
                    for key, im in zip(("before", "repaired"), diffs, strict=True)
                }
    raw = {
        "jaw_continuity": jaws,
        "central_chin_native_pixels": chin,
        "absolute_rgb_error_8bit": regions,
        "definition": "Mean alpha measured on visible facial-only Cycles mattes with the scalp hidden; 4 native photo px between centers. RGB errors use identical upper-face cameras, without a lower-face warp.",
    }
    (root / "coverage.json").write_text(json.dumps(raw, indent=2))
    macro = {}
    for label, spec in cfg["macros"].items():
        original = opaque(photos / (spec["view"] + ".png")).crop(spec["box"])
        files = [root / name / "macros" / (label + ".png") for name in (before, winner)]
        hi = [opaque(p) for p in files]
        if any(im.size != tuple(t * 2 for t in original.size) for im in hi):
            raise ValueError(f"Unexpected macro frustum for {label}")
        pair = [im.resize(original.size, Image.Resampling.LANCZOS) for im in hi]
        row([original, *pair], ["roll-02 at 1:1", "Previous", "Repaired"]).save(
            out / (label + ".png")
        )
        row(
            hi, ["Previous · Cycles native pixels", "Repaired · Cycles native pixels"]
        ).save(out / (label + "-native.png"))
        if label in ("right-brow", "right-sideburn-jaw"):
            bare = [
                opaque(root / n / "macros" / (label + "-exposed.png"))
                for n in (before, winner)
            ]
            row(bare, ["Previous · scalp hidden", "Repaired · scalp hidden"]).save(
                out / (label + "-exposed.png")
            )
        macro[label] = spec["view"]

    def link(href, title):
        return f'<a href="{html.escape(href, quote=True)}">{html.escape(title)}</a>'

    def figure(file, title):
        return (
            "<figure>"
            + f'<a href="plates/{file}"><img loading="lazy" src="plates/{file}" alt="{html.escape(title)}"></a><figcaption>'
            + html.escape(title)
            + "</figcaption></figure>"
        )

    body = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>Veteran · facial groom review</title><style>body{margin:40px auto;padding:0 24px;max-width:1570px;font:16px/1.45 system-ui;background:#202221;color:#eaece8}h1{line-height:1.1}h2{margin-top:2em}a{color:#b6dec8}figure{margin:12px 0}img{display:block;max-width:100%;height:auto}figcaption,small{color:#c4cac5}th,td{text-align:left;padding:5px 20px 5px 0}details{margin:10px 0 24px}nav{display:flex;gap:20px;flex-wrap:wrap}</style><main>",
        "<h1>Veteran · facial groom review</h1><nav>"
        + link("#portraits", "Four views")
        + link("#detail", "Facial detail")
        + link("#tests", "Wardrobe trials")
        + link("#assets", "Files and checks")
        + "</nav>",
        "<p>The source column contains the untouched 512 px roll-02 cells. Both renders use the same signed head, Side-Swept Fringe scalp, lighting and camera. Open any strip at native size.</p>",
        '<section id="portraits"><h2>Four views</h2>',
    ]
    for v in cfg["views"]:
        body.extend(
            [
                figure(v + ".png", v.replace("-", " ").title()),
                "<details><summary>Stock groom and difference images</summary>",
                figure(v + "-stock.png", "Native Short Full before trimming"),
                link(
                    "plates/" + v + "-diff.png",
                    "Absolute RGB difference from the photograph",
                ),
                "</details>",
            ]
        )
    body.append('</section><section id="detail"><h2>Facial detail</h2>')
    for label in macro:
        body.append(figure(label + ".png", label.replace("-", " ").title()))
        body.append(
            link("plates/" + label + "-native.png", "Full-resolution Cycles macro")
        )
        if label in ("right-brow", "right-sideburn-jaw"):
            body.append(
                " · "
                + link(
                    "plates/" + label + "-exposed.png",
                    "Expose the skin beneath the scalp hair",
                )
            )
    body.append('</section><section id="tests"><h2>UE wardrobe trials</h2>')
    for view in ("front", "right", "front-right"):
        names = cfg["trial_variants"]
        row(
            [opaque(photos / (view + ".png"))]
            + [opaque(root / n / "probe" / (view + ".png")) for n in names],
            ["roll-02", *names],
        ).save(out / (view + "-wardrobe.png"))
        body.append(
            link(
                "plates/" + view + "-wardrobe.png",
                "Compare three stock pairs · " + view,
            )
            + " "
        )
    body.append(
        "<p>The Short Full pair supplies the moustache and longer chin fibres. Medium Stubble fills the ear-to-jaw turn. A light selection of the native Soulpatch fills the under-lip transition.</p>"
    )
    body.append(
        "<h3>Ear-to-chin continuity</h3><table><tr><th>Profile</th><th>Previous low-coverage run</th><th>Repaired run</th><th>Median coverage, before → after</th></tr>"
    )
    for v, d in jaws.items():
        a, b = d[before], d[winner]
        body.append(
            f"<tr><td>{v}</td><td>{a['longest_below_4pct_px']:.0f} px</td><td>{b['longest_below_4pct_px']:.0f} px</td><td>{a['median_mean_alpha']:.0%} → {b['median_mean_alpha']:.0%}</td></tr>"
        )
    body.append(
        "</table><p><small>These measurements expose the roots beneath the scalp. Each 4 px station measures mean strand opacity in a small disc along the photographed sideburn and mandible. Low coverage is below 4% mean opacity.</small></p>"
    )
    offsets = [
        v["repaired_median_beard_edge_y"] - v["photograph_landmark_y"]
        for v in chin.values()
        if "repaired_median_beard_edge_y" in v
    ]
    if offsets:
        body.append(
            f"<p>The lower beard edge falls {min(offsets):.0f}–{max(offsets):.0f} px below the marked chin in roll-02. The measurement uses the median last visible beard pixel across nine central columns at 15% opacity. The receipt also gives the signed bare-head landmark for each camera.</p>"
        )
    total = sum(d["retained"] for name, d in trim.items() if name != "Brows")
    body.append(
        f'</section><section id="assets"><h2>Files and checks</h2><p>{total:,} selected native beard, stubble, goatee and moustache follicles. {trim["Brows"]["removed"]} outlying right-brow curves removed. The accepted face, eyes, lashes and evaluated scalp passed reopen verification.</p>'
    )
    body.append(
        " · ".join(
            [
                link(winner + "/Veteran.blend", "Packed Veteran scene"),
                link(winner + "/facial-hair.abc", "Facial curves and brows"),
                link("reopen.json", "Geometry and source verification"),
                link("coverage.json", "Coverage and differences"),
                link("trim/trim.json", "Per-groom trim"),
                link("poses.json", "Root bindings"),
            ]
        )
    )
    body.append("</section></main></html>")
    pending = root / "review.pending.html"
    pending.write_text("".join(body), encoding="utf8")
    pending.replace(root / "review.html")
    return {
        "review": str(root / "review.html"),
        "curves": total,
        "jaw_continuity": {
            v: {n: s["longest_below_4pct_px"] for n, s in by_name.items()}
            for v, by_name in jaws.items()
        },
        "source": reopen["inputs"]["roll_sha256"],
    }

"""Write a portable source-registration and guide review from measured receipts."""

import base64
import html
import io
import json
from pathlib import Path

from PIL import Image


def image(path, caption):
    with Image.open(path) as im:
        buffer = io.BytesIO()
        if "A" in im.getbands():
            plate = Image.new("RGB", im.size, (204, 204, 204))
            plate.paste(im, mask=im.getchannel("A"))
        else:
            plate = im.convert("RGB")
        plate.save(buffer, "PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    title = html.escape(caption)
    return f'<figure><figcaption>{title}</figcaption><img alt="{title}" src="data:image/png;base64,{encoded}"></figure>'


def shell_control(folder, references):
    """Separate the signed donor's silhouette residual from changes made by the groom."""
    import numpy as np
    from .projection import Mesh
    from .photography import MATCHED

    cameras = json.loads((folder / "portrait-cameras.json").read_text())
    with np.load(folder / "geometry.npz") as data:
        shell = Mesh(data["hair_xyz"], data["hair_tri"])
        skin = Mesh(data["xyz"], data["triangles"])
    results = {}
    for name, ref in MATCHED.items():
        if ref not in references:
            continue
        cam = cameras[ref]
        width, height = cam["size"]
        source = (
            np.asarray(Image.open(folder / "refs" / (ref + "_mask.png")).convert("L"))
            > 127
        )
        film = Image.open(folder / "overcast" / (name + "-alpha.png")).convert("RGBA")
        strands = np.asarray(film.getchannel("A")) > 127
        counts = np.zeros(5, dtype=np.int64)
        for y in range(0, height, 128):
            end = min(y + 128, height)
            box = (0, y, width, end)
            ids, shell_depth = shell.raster(cam, box)
            _, skin_depth = skin.raster(cam, box)
            visible = (ids >= 0) & (shell_depth >= skin_depth)
            target, groom = source[y:end], strands[y:end]
            counts += [
                (target & visible).sum(),
                (target | visible).sum(),
                (groom & visible).sum(),
                (groom | visible).sum(),
                (groom & target).sum(),
            ]
        results[name] = {
            "shell_vs_photo_iou": float(counts[0] / max(1, counts[1])),
            "groom_vs_shell_iou": float(counts[2] / max(1, counts[3])),
            "groom_vs_photo_iou": float(counts[4] / max(1, (strands | source).sum())),
        }
    return results


def final(folder):
    """Package native beauty plates, source-space mask overlaps and actual motion receipts."""
    import numpy as np
    from PIL import ImageDraw
    from scipy.ndimage import distance_transform_edt
    from .photography import MATCHED
    from .scan_photography import SCAN_MACROS
    from .fields import save_json
    from .geometry import digest

    folder = Path(folder)
    cfg = json.loads((folder / "case.json").read_text())
    blocks = []
    optics = json.loads((folder / "portrait-optics.json").read_text())
    synthesis = json.loads((folder / "synthesis.json").read_text())
    exports = json.loads((folder / "export-check.json").read_text())
    if not exports["passed"] or exports["bound_sha256"] != synthesis["bound_sha256"]:
        raise ValueError("Export and portrait use different strands")
    passed = sum(
        row["in_requested_bands"]
        for values in optics.values()
        for row in values.values()
    )
    total = sum(map(len, optics.values()))
    status = (
        "Both luminance bands met"
        if passed == total
        else "Full-head luminance target open"
    )
    gate = (
        f"<p><strong>{status}.</strong> {passed} of {total} camera and light pairs "
        "meet both requested bands. Six reference-matched views and the overhead part are measured per rig. "
        '<a href="#portraits">Measurements</a> · <a href="#overcast">Overcast</a> · '
        '<a href="#raking">Raking</a> · <a href="#poses">Posed groom</a></p>'
    )
    blocks.append(
        f"<p>{sum(synthesis['layers'].values()):,} render strands and {synthesis['guides']:,} simulation guides. "
        "The native light positions and exposure are shared with the signed bare head. Click a plate to inspect its native pixels.</p>"
    )
    rows = []
    for rig, by_view in optics.items():
        for name, sample in by_view.items():
            rows.append(
                f"<tr><td>{rig}</td><td>{name}</td><td>{sample['core']:.1f}</td><td>{sample['highlight']:.1f}</td><td>{100 * sample['above_175_fraction']:.2f}%</td></tr>"
            )
    blocks.append(
        "<details><summary>Full-head hair values under the two native rigs</summary>"
        "<p>Values are display-space luminance on visible opaque hair. The core is the median of percentiles 35–60 and the highlight is the median of percentiles 93–97. Requested bands are 32–44 and 85–125.</p>"
        "<table><tr><th>Rig</th><th>Camera</th><th>Core</th><th>Highlight</th><th>At or above 175</th></tr>"
        + "".join(rows)
        + "</table></details>"
    )
    scores = {}
    for rig in ("overcast", "raking"):
        panel = folder / rig
        blocks.append(f'<h3 id="{rig}">{rig.capitalize()}</h3>')
        captures = json.loads((panel / "capture.json").read_text())
        if (
            captures["bound_sha256"] != digest(folder / "bound.npz")
            or captures["look_sha256"] != digest(folder / "appearance-calibration.json")
            or any(
                digest(panel / name) != expected
                for name, expected in captures["images"].items()
            )
        ):
            raise ValueError(f"Stale capture in {rig} review")
        scores[rig] = {}
        overview = Image.new("RGB", (6 * 282, 2 * 282 + 28), (37, 40, 44))
        crop_w, crop_h = 224, 160
        native = Image.new("RGB", (6 * crop_w, 2 * (crop_h + 28)), (37, 40, 44))
        pen = ImageDraw.Draw(overview)
        for index, (name, ref) in enumerate(
            (k, v) for k, v in MATCHED.items() if v in cfg["references"]
        ):
            if ref not in cfg["references"]:
                continue
            source = Image.open(cfg["references"][ref]).convert("RGB")
            film = Image.open(panel / (name + ".png")).convert("RGBA")
            if source.size != film.size:
                raise ValueError(
                    "Native photograph and groom capture use different pixel dimensions"
                )
            beauty = Image.new("RGB", film.size, (204, 204, 204))
            beauty.paste(film, mask=film.getchannel("A"))
            pen.text((index * 282 + 8, 7), name, fill="white")
            for row, panel_image in enumerate((source, beauty)):
                overview.paste(
                    panel_image.resize((282, 282), Image.Resampling.LANCZOS),
                    (282 * index, 28 + row * 282),
                )
            actual = (
                np.array(Image.open(panel / (name + "-alpha.png")).convert("RGBA"))[
                    :, :, 3
                ]
                > 127
            )
            target = (
                np.array(Image.open(folder / "refs" / (ref + "_mask.png")).convert("L"))
                > 127
            )
            # Same native pixels in both panels. Choose a photographed lock
            # inside the visible silhouette and away from mixed edge coverage.
            ys = np.nonzero(target)[0]
            row = int(np.quantile(ys, 0.30))
            col = int(np.argmax(distance_transform_edt(target & actual)[row]))
            x0 = int(np.clip(col - crop_w // 2, 0, source.width - crop_w))
            y0 = int(np.clip(row - crop_h // 2, 0, source.height - crop_h))
            crop_box = (x0, y0, x0 + crop_w, y0 + crop_h)
            dx, dy = (index % 3) * 2 * crop_w, (index // 3) * (crop_h + 28)
            ImageDraw.Draw(native).text(
                (dx + 4, dy + 7), f"{name}   Photo | Groom", fill="white"
            )
            native.paste(source.crop(crop_box), (dx, dy + 28))
            native.paste(beauty.crop(crop_box), (dx + crop_w, dy + 28))
            split = source.copy()
            w, h = source.size
            region = (w // 2, 0, w, h)
            split.paste(beauty.crop(region), region)
            overlay = np.array(source)
            overlay[target & ~actual] = [229, 113, 43]
            overlay[actual & ~target] = [47, 182, 234]
            score = float((actual & target).sum() / (actual | target).sum())
            scores[rig][name] = score
            plate = Image.new("RGB", (w * 4, h + 36), (37, 40, 44))
            for i, (im, title) in enumerate(
                zip(
                    (source, beauty, split, Image.fromarray(overlay)),
                    ("Reference", "Groom", "Center split", "Hair overlap"),
                    strict=True,
                )
            ):
                plate.paste(im, (i * w, 36))
                ImageDraw.Draw(plate).text((i * w + 8, 10), title, fill="white")
            path = panel / (name + "-comparison.png")
            plate.save(path)
            blocks.append(image(path, f"{rig} · {name} · silhouette IoU {score:.3f}"))
        overview.save(panel / "six-views.png")
        native.save(panel / "native-strand-comparison.png")
        blocks.append(
            image(panel / "six-views.png", f"{rig} · photographs above, groom below")
        )
        blocks.append(
            image(
                panel / "native-strand-comparison.png",
                f"{rig} · 1:1 photographed lock and groom",
            )
        )
        for name in ("top-part", *SCAN_MACROS):
            blocks.append(image(panel / (name + ".png"), f"{rig} · {name}"))
    blocks.append('<h3 id="poses">Native poses</h3>')
    for pose in ("head-turn-35", "speech", "blink"):
        blocks.append(
            image(folder / "overcast" / (pose + ".png"), "Native pose · " + pose)
        )
    save_json(folder / "silhouette-comparisons.json", scores)
    save_json(
        folder / "registered-shell-comparisons.json",
        shell_control(folder, cfg["references"]),
    )
    for name in (
        "portrait-optics.json",
        "registered-shell-comparisons.json",
        "overcast/motion-roots.json",
        "clearance.json",
        "motion/replay.json",
        "exposed-skin-audit.json",
        "portrait-camera-audit.json",
        "export-check.json",
    ):
        blocks.append(
            "<details><summary>"
            + html.escape(name)
            + "</summary><pre>"
            + html.escape((folder / name).read_text())
            + "</pre></details>"
        )
    page = guides(folder).read_text(encoding="utf8")
    out = folder / "review.html"
    out.write_text(
        page.replace("Hair registration and guides", "Scalp groom")
        .replace(
            "</style>",
            "figure img{cursor:zoom-in}figure img.native{max-width:none;cursor:zoom-out}</style>",
        )
        .replace(
            "</html>",
            "<script>document.addEventListener('click',e=>{if(e.target.tagName==='IMG')e.target.classList.toggle('native')})</script></html>",
        )
        .replace(
            "<h1>Veteran v2 · Scalp groom</h1>",
            "<h1>Veteran v2 · Scalp groom</h1>" + gate,
        )
        .replace(
            "</main>",
            '<h2 id="portraits">Full-strand comparisons</h2>'
            + "".join(blocks)
            + "</main>",
        ),
        encoding="utf8",
    )
    return out


def guides(folder):
    folder = Path(folder)

    def read(name):
        return json.loads((folder / name).read_text())

    a = read("exposed-skin-audit.json")
    r = read("registration.json")
    g = read("guide-measurement.json")
    c = read("carve.json")
    d = read("locks.json")
    rows = []
    for name, arm in a.items():
        b = arm["by_region"]
        cells = "".join(
            f"<td>{b[n]['p50_mm']:.3f} / {b[n]['p95_mm']:.3f}</td>"
            for n in ("cheeks", "nose", "ears", "neck")
        )
        rows.append("<tr><th>" + html.escape(name) + "</th>" + cells + "</tr>")
    table = (
        "<table><thead><tr><th>Fit</th><th>Cheeks</th><th>Nose</th><th>Ears</th><th>Neck</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )
    images = image(
        folder / "carved-shell-check.png",
        "Six source photographs, depth-tested clay shell and silhouette differences. Orange marks photographed hair beyond the carve. Blue marks carve beyond the photo mask.",
    )
    images += image(
        folder / "guide-wires.png",
        "Native scalp occludes the guide wires. Teal shows geodesic locks and amber shows photographed wisps.",
    )
    w = g["geometry"]
    data = f"<p>{c['selected_triangles']:,} source triangles retained from {c['donor_triangles']:,} at a {c['cutoff_mm']:.2f} mm cutoff. Unit calibration was {r['unit_scale']:.6f}× before the final rigid solve. Held-out errors below are median / p95 in millimetres.</p>"
    detail = f"<p>{len(d['locks'])} guides including {d['decomposition']['hero_wisps']} photo traces. {w['detached_roots']} detached roots, {w['core']['centreline_crossings']} centerline crossings, {w['editable_cubic']['interior_stations']} interior cubic samples and {w['profiles']['crossings_after']} profile crossings. Maximum station turn {g['curvature']['turn_max_deg']:.1f}°. Longest horizontal run on bare upper forehead {g['forehead']['worst_px']:.1f} px.</p>"
    style = "body{max-width:1500px;margin:3rem auto;padding:0 2rem;background:#191c20;color:#edf0f3;font:16px/1.5 system-ui}h1,h2{line-height:1.2}img{max-width:100%;height:auto}figure{margin:2rem 0}figcaption{margin-bottom:.5rem}td,th{padding:.45rem 1rem;text-align:left;border-bottom:1px solid #555}table{border-collapse:collapse}"
    body = (
        "<h1>Veteran v2 · Hair registration and guides</h1>"
        + data
        + table
        + detail
        + images
    )
    body += "<p>Approved head DNA SHA-256 <code>" + r["inputs"]["dna"] + "</code></p>"
    motion = folder / "motion/guide-clearance.json"
    if motion.is_file():
        results = read("motion/guide-clearance.json")
        if results["locks_sha256"] == g["locks_sha256"]:
            body += "<h2>Native guide motion</h2><table><tr><th>Pose</th><th>Detached roots</th><th>Crossings</th><th>Radius contacts</th><th>Interior samples</th></tr>"
            for name, row in results["poses"].items():
                body += (
                    "<tr><th>"
                    + html.escape(name)
                    + "</th>"
                    + "".join(
                        f"<td>{row[key]}</td>"
                        for key in (
                            "detached_roots",
                            "centreline_crossings",
                            "radius_contacts_beyond_follicle",
                            "interior_stations",
                        )
                    )
                    + "</tr>"
                )
            body += "</table>"
            for pose in results["poses"]:
                plate = folder / "motion" / (pose + "-guides.png")
                if plate.is_file():
                    body += image(
                        plate, pose + " · Approved portrait and transported guide wires"
                    )
    path = folder / "guide-review.html"
    path.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Veteran v2 · Hair registration and guides</title><style>'
        + style
        + "</style><main>"
        + body
        + "</main></html>",
        encoding="utf8",
    )
    return path

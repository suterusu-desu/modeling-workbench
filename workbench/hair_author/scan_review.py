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


def final(folder):
    """Package native beauty plates, source-space mask overlaps and actual motion receipts."""
    import numpy as np
    from PIL import ImageDraw
    from .photography import MACROS, MATCHED
    from .fields import save_json

    folder = Path(folder)
    cfg = json.loads((folder / "case.json").read_text())
    blocks = []
    scores = {}
    for rig in ("overcast", "raking"):
        panel = folder / rig
        scores[rig] = {}
        for name, ref in MATCHED.items():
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
        for name in ("top-part", *MACROS):
            blocks.append(image(panel / (name + ".png"), f"{rig} · {name}"))
    for pose in ("head-turn-35", "speech", "blink"):
        blocks.append(
            image(folder / "overcast" / (pose + ".png"), "Native pose · " + pose)
        )
    save_json(folder / "silhouette-comparisons.json", scores)
    for name in (
        "portrait-optics.json",
        "overcast/motion-roots.json",
        "clearance.json",
        "motion/replay.json",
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
        page.replace(
            "</main>",
            "<h2>Physically rendered groom</h2>" + "".join(blocks) + "</main>",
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

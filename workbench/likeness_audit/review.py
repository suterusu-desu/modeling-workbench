"""Publish registered portraits and native pixel crops beside the quantitative gate."""

from html import escape
import os
from pathlib import Path
from urllib.parse import quote

from PIL import Image
import numpy as np

from .audit import VIEWS, read
from .features import rgb
from .surface import aligned_original


def publish(root, config, baseline):
    root = Path(root)
    audit = root / "likeness-audit"
    dest = audit / "plates"
    dest.mkdir(exist_ok=True)
    result, prior = read(audit / "audit.json"), read(baseline)
    refdir = Path(config["pack"]) / "normalized"
    images = Path(config["images"])
    old = Path(config["face_control_images"])

    def url(path):
        return quote(os.path.relpath(path, root).replace(os.sep, "/"), safe="/:.")

    def link(path, title):
        return '<a href="' + url(path) + '">' + escape(title) + "</a>"

    def picture(path, title):
        return (
            '<figure><a href="'
            + url(path)
            + '"><img src="'
            + url(path)
            + '" alt="'
            + escape(title)
            + '"></a><figcaption>'
            + escape(title)
            + "</figcaption></figure>"
        )

    sections = []
    numbers = []
    for key, name in VIEWS.items():
        row = result["views"][key]
        floor = prior["views"][key]
        ref = refdir / (key + ".png")
        candidate = images / (name + ".png")
        photo = rgb(ref)
        cur = rgb(candidate)
        diff = dest / (key + "-diff-4x.png")
        Image.fromarray(
            np.minimum(255, 4 * np.abs(cur.astype("i2") - photo)).astype("u1")
        ).save(diff)
        sections.append(
            "<h3>"
            + escape(key)
            + "</h3><div class='grid'>"
            + picture(ref, "Original view")
            + picture(old / (name + ".png"), "Matched floor")
            + picture(candidate, "Candidate")
            + picture(diff, "Absolute difference ×4")
            + "</div>"
        )
        if "regions" in row:
            for region in ("eyes_brows", "cheeks_nose_under_eye", "jaw_mouth_chin"):
                box = row["regions"]["pack"][region]["box"]
                x, y, x1, y1 = box
                crop = dest / (key + "-" + region + ".png")
                Image.fromarray(
                    np.concatenate((photo[y:y1, x:x1], cur[y:y1, x:x1]), axis=1)
                ).save(crop)
                sections.append(
                    "<details><summary>"
                    + escape(region.replace("_", " "))
                    + " · native pixels</summary>"
                    + picture(crop, "Photograph and candidate")
                    + "</details>"
                )
        if "arcface_vs_original" in row:
            numbers.append(
                "<tr><th>"
                + escape(key)
                + "</th><td>%.3f</td><td>%.3f</td><td>%.3f</td><td>%.1f → %.1f</td></tr>"
                % (
                    floor["arcface_vs_original"],
                    row["arcface_vs_original"],
                    row["arcface"],
                    floor["jaw"]["p95_px"],
                    row["jaw"]["p95_px"],
                )
            )
    original = Path(config["original"])
    lm = np.load(audit / "landmarks.npz")
    aligned, _, _ = aligned_original(
        rgb(original), lm["original_native"], lm["front_photo"], photo.shape[:2]
    )
    original_view = dest / "original-aligned.png"
    Image.fromarray(aligned).save(original_view)
    gate = "Face checkpoint passed" if result["passed"] else "Face checkpoint held"
    poses = (
        "<div class='grid'>"
        + "".join(
            picture(images / (k + ".png"), k)
            for k in ("blink", "speech", "jaw-open", "head-turn-35")
        )
        + "</div>"
    )
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Veteran likeness review</title>
<style>body{background:#191b1d;color:#ece9e2;font:16px/1.5 system-ui;margin:2vw auto;padding:0 2vw;max-width:1700px}a,summary{color:#a4d6d1}h1,h2,h3{margin:1.1em 0 .4em}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}figure{margin:0}img{width:100%;display:block;background:#ccc}figcaption{padding:.4em 0}details img{width:auto;max-width:100%}table{border-collapse:collapse}td,th{padding:.4em 1em;text-align:left;border-bottom:1px solid #555}</style>"""
    html += (
        "<h1>Veteran · face identity</h1><p>"
        + gate
        + " · 1254 px source photographs</p>"
    )
    html += (
        "<div class='grid'>"
        + picture(original_view, "Original portrait, registered")
        + picture(images / "front.png", "Native DNA and bound facial groom")
        + picture(audit / "original-split.png", "Original and candidate center split")
        + picture(audit / "original-diff-4x.png", "Absolute difference ×4")
        + "</div>"
    )
    html += (
        "<h2>Face measurements</h2><table><tr><th>View</th><th>Floor vs original</th><th>Candidate vs original</th><th>Candidate vs view</th><th>Jaw p95, px</th></tr>"
        + "".join(numbers)
        + "</table>"
    )
    html += "<p>Face-only controls retain the floor scalp and framing around the photographic face. The full-head gate uses the unmodified original views.</p>"
    if result["failures"]:
        html += "<p>" + escape(", ".join(result["failures"])) + "</p>"
    html += (
        "<p>"
        + " · ".join(
            link(path, label)
            for path, label in (
                (audit / "audit.json", "Likeness audit"),
                (root / "poses/replay.json", "Native pose replay"),
                (root / "facial-hair/verification.json", "Swept strand clearance"),
                (root / "photo-fit.json", "Metric rest fit"),
                (root / "lookdev/photo-transfer.json", "Photographic material"),
                (root / "facial-hair/ue-bound/bindings.json", "UE peachfuzz binding"),
            )
        )
        + "</p>"
    )
    html += (
        "<h2>Native poses</h2>"
        + poses
        + "<h2>View comparisons</h2>"
        + "".join(sections)
        + "</html>"
    )
    (root / "review.html").write_text(html, encoding="utf8")

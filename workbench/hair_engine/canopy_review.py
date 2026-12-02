"""Compare native hair captures against the same locked cameras and original photo crops."""

from html import escape
from pathlib import Path
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..strand_lss import json_file
from .registration import photo_mask


def sample_texture(rgb):
    light = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2GRAY)
    soft = cv2.GaussianBlur(light, (0, 0), 1.1)
    gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=3)

    def local(v):
        return cv2.GaussianBlur(v, (0, 0), 2.3)

    x, y = local(gx * gx - gy * gy), local(2 * gx * gy)
    mag = np.hypot(x, y)
    return (
        np.stack((x, y), -1) / np.maximum(1e-12, mag[..., None]),
        mag,
        local(gx * gx + gy * gy),
    )


def strand_metrics(ref, rgb, target, observed):
    a, p, energy = sample_texture(ref)
    b, q, _ = sample_texture(rgb)
    interior = cv2.erode(target.astype("u1"), np.ones((7, 7), "u1")).astype(bool)
    common = interior & observed
    u = common & (p > 0.012) & (q > 0.003) & (p > energy * 0.4)
    error = np.rad2deg(0.5 * np.arccos(np.clip((a * b).sum(2), -1, 1)))
    return {
        "mask_iou": float(
            np.sum(target & observed) / max(1, np.sum(target | observed))
        ),
        "target_coverage": float(np.sum(target & observed) / max(1, target.sum())),
        "supported_direction_pixels": int(u.sum()),
        "median_axis_error_deg": float(np.median(error[u])) if u.any() else None,
    }


def open_rgb(path):
    with Image.open(path) as file:
        rgba = file.convert("RGBA")
    field = Image.new("RGBA", rgba.size, (200, 200, 200, 255))
    field.alpha_composite(rgba)
    return np.asarray(field.convert("RGB"))


def matte(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"))[:, :, 3] > 127


def triptych(images, titles):
    h, w = images[0].shape[:2]
    board = Image.new("RGB", (3 * w, h + 30), (25, 26, 29))
    label = ImageDraw.Draw(board)
    for i, (img, title) in enumerate(zip(images, titles, strict=True)):
        board.paste(Image.fromarray(img), (i * w, 30))
        label.text((i * w + 8, 8), title, fill=(235, 235, 235))
    return board


def publish(base, proof, regions, output, observations=None, experiments=None):
    base, proof, output = map(Path, (base, proof, output))
    cfg = json.loads((base / "case.json").read_text())
    out = output / "plates"
    out.mkdir(exist_ok=True, parents=True)
    raws, cards, macros = {}, [], []
    titles = ["Roll-02 photograph", "Previous physical groom", "Reconstructed strands"]
    for view in ("front", "front-right", "right", "front-left", "left", "back"):
        photo_path = Path(cfg["haired"]) / (view + ".png")
        _, photo_hair = photo_mask(photo_path)
        paths = [
            photo_path,
            base / "renders" / (view + ".png"),
            proof / "renders" / (view + ".png"),
        ]
        images = [open_rgb(p) for p in paths]
        masks = [matte(p / "matte" / (view + ".png")) for p in (base, proof)]

        def compare(images, target, masks):
            return {
                name: strand_metrics(images[0], image, target, mask)
                for name, image, mask in zip(
                    ("stock", "candidate"), images[1:], masks, strict=True
                )
            }

        raws[view] = compare(images, photo_hair, masks)
        triptych(images, titles).save(out / (view + ".png"))
        cards.append((view, view))
        for name, box in regions.get(view, {}).items():
            x0, y0, x1, y1 = box
            q = np.s_[y0:y1, x0:x1]
            pieces = [im[q] for im in images]
            triptych(pieces, titles).save(out / (name + ".png"))
            raws[name] = compare(pieces, photo_hair[q], [m[q] for m in masks])
            macros.append((name, name.replace("-", " ")))

        # Navy=target alone, orange=unwanted groom, pale gray=both.
        def occupancy(mask):
            rgb = np.full((*mask.shape, 3), 35, np.uint8)
            rgb[mask & photo_hair] = [188, 194, 197]
            rgb[photo_hair & ~mask] = [73, 148, 249]
            rgb[mask & ~photo_hair] = [247, 148, 61]
            return rgb

        Image.fromarray(np.concatenate([occupancy(m) for m in masks], axis=1)).save(
            out / (view + "-coverage.png")
        )
    json_file(output / "measurements.json", raws)
    html = [
        '<!doctype html><meta charset="utf-8"><title>Veteran · photographic groom study</title>',
        "<style>body{background:#1a1b1e;color:#ededed;font:16px/1.5 system-ui;margin:24px auto;max-width:1440px;padding:0 20px}a{color:#9ecaff}img{display:block;max-width:100%;height:auto;margin:8px 0}h2{margin-top:36px}figure{margin:12px 0}section{border-top:1px solid #48494d;padding:8px 0}th,td{border-bottom:1px solid #47484a;padding:5px 16px;text-align:left}</style>",
        "<h1>Veteran · photographic groom study</h1>",
        "<p>Roll-02, the previous physical groom, and the new physical groom share the registered upper-face cameras. The two Cycles arms share the locked head, studio and neutral pose. The original turnaround has its own baked lighting. Open an image for its native pixels.</p>",
    ]
    if observations:
        html.extend("<p>" + escape(v) + "</p>" for v in observations)
    html.append(
        '<a href="plates/front.png"><img src="plates/front.png" alt="Front comparison"></a>'
    )
    if experiments:
        html.append("<h2>Controlled experiments</h2>")
        for item in experiments:
            href = escape(item["file"], quote=True)
            html.append(
                '<p><a href="'
                + href
                + '">'
                + escape(item["title"])
                + "</a> · "
                + escape(item["finding"])
                + "</p>"
            )
    for title, items in (("Native crops", macros), ("Six full-head cameras", cards)):
        html.append("<h2>" + title + "</h2>")
        for v, label in items:
            html.append(
                "<section><h3>"
                + escape(label)
                + '</h3><a href="plates/'
                + v
                + '.png"><img loading="lazy" src="plates/'
                + v
                + '.png"></a>'
            )
            if title.startswith("Six"):
                html.append(
                    '<a href="plates/'
                    + v
                    + '-coverage.png">Matte errors in both grooms</a> · blue marks missing photographic hair and orange marks excess groom.'
                )
            html.append("</section>")
    html.extend(
        [
            "<p>Directional residual is the median acute angle between local structure tensors on mutually supported hair pixels. Each comparison records its sample count. The photographs do not provide strand depth or scalp-root identity.</p>",
            '<a href="measurements.json">Measurements and mask agreement</a>',
        ]
    )
    for name, label in (
        ("five-poses.json", "Native geometry in five poses"),
        ("assembly.json", "Assembly provenance"),
        ("full-head.blend", "Editable native groom"),
        ("groom.glb", "Bureau strands"),
        ("rtxcr/DampRibbons.gltf", "RTXCR damp strand layer"),
        ("lss-proof.json", "Export validation"),
    ):
        path = proof / name
        if path.is_file():
            href = escape(Path(os.path.relpath(path, output)).as_posix(), quote=True)
            html.append(' · <a href="' + href + '">' + label + "</a>")
    (output / "review.html").write_text("\n".join(html), encoding="utf8")

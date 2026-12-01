"""Publish the measured facial gate for a bounded, photo-registered scan conformance."""

import html
import json
from pathlib import Path

import numpy as np
from PIL import ImageChops

from ..tripo_workflow import bakeoff, packs
from .scan_review import difference, plate, region_rgb
from .scan_photos import rendered_stroma


def publish(root):
    root = Path(root)
    out = root / "review-plates"
    out.mkdir(exist_ok=True)
    base = Path("renders/full/overcast")
    raw = Path("renders/cage/overcast/neutral")
    native = packs.read(root / "poses/replay.json")
    clearance = packs.read(root / "eye-clearance-audit.json")
    exterior = packs.read(root / "exterior-replay.json")
    acting = packs.read(root / "performance-clearance.json")
    test_hits = sum(any(row["exterior_contacts_lr"]) for row in exterior.values())
    acting_hits = sum(any(row["exterior_contacts_lr"]) for row in acting.values())
    movement = packs.read(root / "bounded-orbit.json")["serialized_max_movement_mm"]

    def picture(path, caption):
        path = html.escape(Path(path).as_posix(), quote=True)
        return f'<figure><a href="{path}"><img loading="lazy" src="{path}" alt="{html.escape(caption)}"></a><figcaption>{html.escape(caption)}</figcaption></figure>'

    parts = []
    metrics = {}
    for name in ("front", "left-profile", "right-profile", "front-left", "front-right"):
        a = raw / (name + ".png")
        b = base / "neutral" / (name + ".png")
        cage, covered = bakeoff.plate(root / a)
        face, mask = bakeoff.plate(root / b)
        if face.size != cage.size:
            raise ValueError("Unmatched camera resolution")
        region = (np.asarray(covered) > 0) & (np.asarray(mask) > 0)
        err = np.asarray(ImageChops.difference(cage, face))
        metrics[name] = {
            "common_foreground_mae_rgb": float(err[region].mean()),
            "foreground_iou": float(
                region.sum()
                / ((np.asarray(covered) > 0) | (np.asarray(mask) > 0)).sum()
            ),
        }
        if name == "front":
            metrics[name]["rendered_iris_rgb"] = rendered_stroma(root, root / b)
            metrics[name]["rendered_skin_rgb"] = {
                label: region_rgb(im).tolist()
                for label, im in (
                    ("cage", cage),
                    ("native", face),
                    ("bare_photograph", plate(root / "photography/front/plate.png")),
                )
            }
        d = Path("review-plates") / (name + "-diff-4x.png")
        split = Path("review-plates") / (name + "-split.png")
        difference(cage, face).save(root / d)
        bakeoff.split(cage, face).save(root / split)
        figures = "".join(
            picture(x, l)
            for x, l in [
                (a, "Winning Tripo scan"),
                (b, "Conformed head"),
                (split, "Center split"),
                (d, "4× RGB difference"),
            ]
        )
        parts.append(f'<h2>{name}</h2><div class="grid">{figures}</div>')
    for heading, files in [
        (
            "Native macros",
            [
                (base / "macros" / (k + ".png"), k)
                for k in ("eyes", "cheek", "jaw", "ear")
            ],
        ),
        (
            "Blink and speech",
            [(base / pose / "detail.png", pose) for pose in ("blink", "speech")],
        ),
    ]:
        parts.append(
            f'<h2>{heading}</h2><div class="grid">'
            + "".join(picture(path, title) for path, title in files)
            + "</div>"
        )
    rows = []
    for pose in ("neutral", "blink", "speech"):
        cells = []
        for role in ("eyeLeft", "eyeRight"):
            r = clearance[pose][role]
            cells.append(str(r["components"]["exterior"]["triangle_pairs"]))
            cells.append(str(r["components"]["socket_lining"]["triangle_pairs"]))
            cells.append(
                str(sum(v["lining_first_hits"] for v in r["visibility"].values()))
            )
        rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in [pose, *cells]) + "</tr>")
    links = {
        p: title
        for p, title in [
            ("veteran_head.dna", "Standalone DNA"),
            ("bounded-orbit.json", "Serialized surface changes"),
            ("exterior-replay.json", "Exterior lid sweep"),
            ("performance-clearance.json", "Every acting frame"),
            ("eye-clearance-audit.json", "Socket lining and visibility"),
            ("optical-isolation/neutral-lining.png", "Neutral lining false color"),
            ("poses/replay.json", "OpenRigLogic replay"),
            ("facial-hair/verification.json", "Posed follicle checks"),
            ("lookdev/skin-domains.json", "Pinna and neck pigment sources"),
            ("photography/inputs.json", "Clean photo sources"),
            ("lookdev/iris.json", "Iris calibration"),
            ("review-plates/metrics.json", "Matched camera measurements"),
        ]
    }
    report = {
        "views": metrics,
        "dna_sha256": packs.sha(root / "veteran_head.dna"),
        "runtime": native["version"],
    }
    packs.write(out / "metrics.json", report)
    parts.append(
        "<p>"
        + " · ".join(f'<a href="{f}">{title}</a>' for f, title in links.items())
        + "</p>"
    )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Veteran v3 face review</title><style>body{{font:16px system-ui;background:#181a1b;color:#eee;margin:3vw auto;width:95%;max-width:1680px}}a{{color:#a4d8ea}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:8px}}figure{{margin:0}}img{{width:100%;background:#ccc}}td,th{{text-align:left;padding:4px 12px}}h2{{margin:2rem 0 .5rem}}</style>
<h1>Veteran v3 face review</h1><p>OpenRigLogic {native["version"]} · {native["joints"]} joints · {native["psds"]} PSDs · {exterior["speech"]["active_wrinkles"]} active wrinkle outputs in the speech sample.</p>
<p>The largest serialized head adjustment was {movement["head"]:.3f} mm. Maximum left globe displacement was {movement["eyeLeft"]:.3f} mm. Exterior lid contact occurred in {test_hits} of {len(exterior)} test poses and {acting_hits} of {len(acting)} acting frames. The table gives the independent inner eye-pocket results.</p>
<table><tr><th rowspan="2">Pose</th><th colspan="3">Anatomical left</th><th colspan="3">Anatomical right</th></tr><tr><th>Exterior pairs</th><th>Lining pairs</th><th>Lining first-hit rays</th><th>Exterior pairs</th><th>Lining pairs</th><th>Lining first-hit rays</th></tr>{"".join(rows)}</table>
<p>First-hit counts compare only the head skin and eyeball meshes across five angles. The optical isolation render shows where lining reaches the camera in the fully shaded eye. Each image opens at native resolution. The scan and conformed head share camera, illumination and exposure.</p>"""
    (root / "review.html").write_text(
        page + "".join(parts) + "</html>", encoding="utf8"
    )

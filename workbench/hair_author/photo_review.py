"""Publish paired native portraits, center splits, silhouette errors and pose proofs."""

from html import escape
import os
from pathlib import Path
from urllib.parse import quote
import numpy as np
from PIL import Image, ImageDraw

from ..likeness_audit.audit import VIEWS, digest, read, save
from ..likeness_audit.features import rgb
from ..likeness_audit.metrics import hair_metrics
from .photography import MACROS


def publish(case, folder):
    case = read(case)
    folder = Path(folder)
    ref = Path(case["pack"]) / "normalized"
    base = Path(case["baseline_hair"])
    audit = read(folder / "likeness-audit/audit.json")
    motion = read(folder / "motion-roots.json")
    export = read(folder / "export-check.json")
    clearance = read(folder / "clearance.json")
    reopened = read(folder / "blender-roundtrip.json")
    if reopened["blend_sha256"] != digest(folder / "layered-groom.blend") or export[
        "groomSHA256"
    ] != digest(folder / "groom.glb"):
        raise ValueError("Groom files differ from their native readbacks")
    actual = folder / "overcast"
    floor_audit = read(folder / "registered-floor/likeness-audit/audit.json")
    for key, name in VIEWS.items():
        for filename, receipt in [
            (name + ".png", "beauty_sha256"),
            (name + "-alpha.png", "matte_sha256"),
        ]:
            if digest(actual / filename) != audit["views"][key][receipt]:
                raise ValueError(
                    "Audit does not describe the displayed frame " + filename
                )
    native_size = Image.open(ref / "front.png").size
    for stage in ("overcast", "raking", "detail", "control"):
        dst = folder / "registered-floor" if stage == "control" else folder
        sampled = read(dst / ("sampling-" + stage + ".json"))
        expected_views = (
            [*MACROS, "macro-forelock", "head-turn-35", "speech", "blink"]
            if stage == "detail"
            else list(VIEWS.values())
        )
        if (
            set(sampled["views"]) != set(expected_views)
            or tuple(sampled["native_grid"]) != native_size
        ):
            raise ValueError("Incomplete camera coverage for " + stage)
        for file, expected in sampled.get("native_sha256", {}).items():
            if digest(dst / sampled["lighting"] / file) != expected:
                raise ValueError(
                    "Displayed capture differs from the sampling receipt: " + file
                )
        for name in sampled["views"]:
            with Image.open(dst / sampled["lighting"] / (name + ".png")) as image:
                if image.size != native_size:
                    raise ValueError("Incorrect native dimensions for " + name)
                image.verify()
    plate = folder / "comparisons"
    plate.mkdir(exist_ok=True)

    def url(path):
        return quote(os.path.relpath(path, folder).replace(os.sep, "/"), safe="/:.")

    def link(path, label):
        return f'<a href="{url(path)}">{escape(label)}</a>'

    def figure(path, label):
        return f'<figure><a href="{url(path)}"><img loading="lazy" src="{url(path)}" alt="{escape(label)}"></a><figcaption>{escape(label)}</figcaption></figure>'

    passed = (
        audit["passed"]
        and clearance["passed"]
        and export["passed"]
        and reopened["max_error_m"] == 0
    )
    title = (
        "Numerical checks passed · visual review pending"
        if passed
        else "Full-head gate held"
    )
    body = [
        f"<h1>Photographic scalp groom</h1><p><strong>{title}</strong> · {sum(motion['retained'][k] for k in ('HairMain', 'BabyHairFront', 'BabyHairBack')):,} render strands · {motion['retained']['Guides']:,} motion guides · {export['totalSegmentsIncludingGuides']:,} segments.</p>"
    ]
    body += [
        "<p>"
        + " · ".join(
            link(folder / k, label)
            for k, label in [
                ("likeness-audit/audit.json", "Full likeness audit"),
                ("clearance.json", "Four-pose clearance"),
                ("motion-roots.json", "Root measurements"),
                ("blender-roundtrip.json", "Blender reopen"),
                ("export-check.json", "LSS readback"),
                ("registered-floor/likeness-audit/audit.json", "Matched Pass 2 floor"),
                ("layer-controls/identity-layer-control.json", "Identity by layer"),
                ("stereo-correspondence.json", "Cross-view hair correspondence"),
                ("scalp-lookdev/underlay.json", "Scalp donor and hairline mask"),
                ("groom.glb", "Bureau groom"),
                ("rtxcr/HairMain.gltf", "RTXCR main strands"),
                ("layered-groom.blend", "Editable Geometry Nodes"),
            ]
        )
        + "</p>"
    ]
    body += [
        "<table><thead><tr><th>View</th><th>Pass 2 hair IoU</th><th>Current hair IoU</th><th>Exposed scalp</th><th>Patch contrast / target floor</th><th>Flow error</th><th>Original identity</th></tr></thead><tbody>"
    ]
    for v, s in audit["views"].items():
        h = s["hair"]
        old_iou = floor_audit["views"][v]["hair"]["iou"]
        identity = (
            f"{s['arcface_vs_original']:.3f}" if "arcface_vs_original" in s else "—"
        )
        body.append(
            f"<tr><th>{escape(v)}</th><td>{old_iou:.3f}</td><td>{h['iou']:.3f}</td><td>{h['exposed_scalp_fraction']:.2%}</td><td>{h['render_contrast']:.1f} / {h['reference_contrast_floor']:.1f}</td><td>{h['gabor_error_deg']:.1f}°</td><td>{identity}</td></tr>"
        )
    body += ["</tbody></table>"]
    inspection_path = folder / "visual-inspection.json"
    if inspection_path.is_file():
        inspection = read(inspection_path)
        for file, checksum in inspection["images"].items():
            if digest(folder / file) != checksum:
                raise ValueError(
                    "The visual assessment refers to a different image: " + file
                )
        body.append(
            "<h2>Visual inspection</h2><ul>"
            + "".join(
                "<li>" + escape(note) + "</li>" for note in inspection["observations"]
            )
            + "</ul>"
        )
    body.append(
        f"<p>Every view requires hair IoU ≥ 0.850 and exposed scalp ≤ 1.50%. The original photographs set the full-head ArcFace floor at {audit['reference_identity_floor']:.3f}.</p>"
    )
    diagnostics = read(folder / "layer-controls/identity-layer-control.json")["views"]
    body.append(
        "<details><summary>Reciprocal identity controls</summary><p>Each diagnostic swaps the union of the two scalp-hair masks. The uncovered face and the photographic surroundings therefore contribute separately to the scores.</p><table><tr><th>View</th><th>Render</th><th>Photographic hair on rendered face</th><th>Rendered hair on photographic face</th></tr>"
    )
    for name, pair in diagnostics.items():
        body.append(
            f"<tr><th>{escape(name)}</th><td>{pair['render']:.3f}</td><td>{pair['photographic_hair_on_render']:.3f}</td><td>{pair['rendered_hair_on_photo']:.3f}</td></tr>"
        )
    body.append("</table></details>")
    if (folder / "section-trial.json").is_file():
        section = read(folder / "section-trial.json")
        shots = read(folder / "traced-section/comparison.json")
        body.append(
            "<details><summary>Photographed forelock</summary><p>"
            + f"{section['retained']} of {section['traced']} edited shafts passed four-pose clearance and bend checks. Orange marks the observed path and blue the skin-clear reconstruction.</p><div class='grid'>"
            + "".join(
                figure(folder / "traced-section" / (v + ".png"), v) for v in diagnostics
            )
            + "</div><p>Original photograph, previous groom, and fitted section at native resolution.</p><div class='grid'>"
            + "".join(
                figure(
                    folder / "traced-section" / (v + "-comparison.png"),
                    f"{v} · mean absolute RGB error {row['initial_mae']:.1f} → {row['final_mae']:.1f}",
                )
                for v, row in shots.items()
            )
            + "</div></details>"
        )
    if audit["failures"]:
        body += [
            "<p>Open checks include " + escape(", ".join(audit["failures"])) + ".</p>"
        ]
    body.append(
        "<p>The original photographs are 1254 × 1254. The absolute difference includes the photographic illumination. The raking rig provides a second lighting comparison on the same fitted head.</p>"
    )
    lighting = {}
    cameras = read(case["cameras"])
    for light in ("overcast", "raking"):
        lighting[light] = {}
        body.append("<h2>" + light.capitalize() + "</h2>")
        sheet = Image.new("RGB", (6 * 308, 2 * 308 + 32), "#cccccc")
        for i, (v, n) in enumerate(VIEWS.items()):
            original = rgb(ref / (v + ".png"))
            candidate = rgb(folder / light / (n + ".png"))
            height, width = candidate.shape[:2]
            cut = width // 2
            split = candidate.copy()
            split[:, :cut] = original[:, :cut]
            delta = np.minimum(255, 4 * abs(candidate.astype("i2") - original)).astype(
                "u1"
            )
            matte = (
                np.asarray(
                    Image.open(folder / light / (n + "-alpha.png")).getchannel("A")
                )
                > 127
            )
            target = (
                np.asarray(
                    Image.open(
                        base / "refs" / (("face" if v == "front" else v) + "_mask.png")
                    ).convert("L")
                )
                > 127
            )
            error = np.full_like(original, 205)
            key = "face" if v == "front" else v
            observed = (
                audit["views"][v]["hair"]
                if light == "overcast"
                else hair_metrics(
                    original,
                    candidate,
                    target,
                    matte,
                    cameras[key]["head_window"]["width"],
                )
            )
            lighting[light][v] = {
                k: observed[k]
                for k in (
                    "iou",
                    "exposed_scalp_fraction",
                    "render_contrast",
                    "reference_contrast_floor",
                    "gabor_error_deg",
                )
            }
            error[target & matte] = 55
            error[target & ~matte] = (220, 71, 39)
            error[matte & ~target] = (48, 108, 215)
            tag = f"{light}-{v}"
            for suffix, pic in [
                ("split", split),
                ("diff-4x", delta),
                ("coverage", error),
            ]:
                Image.fromarray(pic).save(plate / f"{tag}-{suffix}.png")
            for j, pic in enumerate((original, candidate)):
                sheet.paste(
                    Image.fromarray(pic).resize((308, 308), Image.Resampling.LANCZOS),
                    (308 * i, 308 * j + 32),
                )
            ImageDraw.Draw(sheet).text((308 * i + 6, 8), v, fill="black")
            body.append(
                "<details><summary>"
                + escape(v)
                + "</summary><div class='grid'>"
                + figure(ref / (v + ".png"), "Original")
                + figure(folder / light / (n + ".png"), "Native render")
                + figure(plate / (tag + "-split.png"), "Center split")
                + figure(plate / (tag + "-diff-4x.png"), "Absolute difference ×4")
                + figure(plate / (tag + "-coverage.png"), "Red missing · blue excess")
                + "</div></details>"
            )
        path = plate / (light + "-six-view.jpg")
        sheet.save(path, quality=93)
        body.append(figure(path, "Original views above · rendered views below"))
    save(plate / "dual-light.json", lighting)
    body.append(
        "<p>"
        + link(plate / "dual-light.json", "Hair measurements under both light rigs")
        + "</p>"
    )
    body.append("<h2>Native detail</h2><div class='grid'>")
    for n in (*MACROS, "macro-forelock"):
        body.append(
            figure(
                folder / "overcast" / (n + ".png"),
                n.removeprefix("macro-").replace("-", " "),
            )
        )
    beard_box = audit["views"]["front"]["regions"]["pack"]["jaw_mouth_chin"]["box"]
    for name, image in [
        ("Original beard", ref / "front.png"),
        ("Neutral beard", actual / "front.png"),
        ("Speech beard", actual / "speech.png"),
    ]:
        path = plate / (name.lower().replace(" ", "-") + ".png")
        with Image.open(image) as full:
            full.crop(beard_box).save(path)
        body.append(figure(path, name + " · native crop"))
    body.append("</div><h2>Native motion</h2><div class='grid'>")
    for n in ("head-turn-35", "speech", "blink"):
        body.append(figure(folder / "overcast" / (n + ".png"), n))
    body.append("</div>")
    skin = Path(case["neutral"]).parent.parent
    body.append(
        "<p>"
        + link(skin / "review.html", "Face checkpoint")
        + " · "
        + link(skin / "poses/replay.json", "OpenRigLogic verification")
        + "</p>"
    )
    html = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Photographic scalp groom</title><style>body{background:#181a1b;color:#eae6de;font:16px/1.5 system-ui;margin:2vw auto;padding:0 3vw;max-width:1700px}a,summary{color:#9acac7}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px}figure{margin:10px 0}img{max-width:100%;display:block;background:#ccc}figcaption{padding:.3em 0}table{border-collapse:collapse}th,td{padding:.36em 1em;text-align:left;border-bottom:1px solid #555}</style>'
        + "".join(body)
        + "</html>"
    )
    (folder / "review.html").write_text(html, encoding="utf8")

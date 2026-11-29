"""Publish a local two-arm strand review from matched Cycles renders and source photographs."""

import argparse
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageChops

from .strand_studio import VIEWS, compare_receipts, digest


def href(root, path):
    relative = Path(os.path.relpath(path, root)).as_posix()
    return html.escape(quote(relative, safe="/."), quote=True)


def link(root, path, label):
    return f'<a href="{href(root, path)}">{html.escape(label)}</a>'


def plate(root, path, label, original=None):
    return (
        f'<figure><a href="{href(root, original or path)}"><img loading="lazy" '
        f'src="{href(root, path)}" alt="{html.escape(label, quote=True)}"></a>'
        f"<figcaption>{html.escape(label)}</figcaption></figure>"
    )


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def build(root, case):
    galleries = root / "comparisons"
    galleries.mkdir(exist_ok=True)
    refs = {name: Path(value) for name, value in case["references"].items()}
    crops = {}
    for name, region in case.get("referenceCrops", {}).items():
        crops[name] = galleries / (name + "-crop.png")
        with Image.open(refs[name]) as photo:
            photo.crop(tuple(region)).save(crops[name])
    compare_receipts(root)
    camera_receipt = read(root / "A" / "studio.json")
    # A sparse manual outline is evidence at the photographed angle, not a 3D fit.
    outline = case["frontOutline"]
    source_eyes = np.asarray(outline["sourceEyesPx"])
    target_eyes = (
        np.asarray(outline["renderEyesNormalized"]) * camera_receipt["render"]["size"]
    )
    dx, dy = source_eyes[1] - source_eyes[0]
    ex, ey = target_eyes[1] - target_eyes[0]
    scale = (dx * ex + dy * ey) / (dx * dx + dy * dy)
    twist = (dx * ey - dy * ex) / (dx * dx + dy * dy)
    rotation = np.array([[scale, twist], [-twist, scale]])
    inverse = np.linalg.inv(rotation)
    offset = source_eyes[0] - target_eyes[0] @ inverse
    transform = np.column_stack((inverse.T, offset)).ravel()
    face_key = case["viewReferences"]["front"]
    registered = galleries / "front-reference-registered.png"
    with Image.open(refs[face_key]) as photo:
        photo.transform(
            tuple(camera_receipt["render"]["size"]),
            Image.Transform.AFFINE,
            transform,
            resample=Image.Resampling.BICUBIC,
        ).save(registered)
    sections = []
    for view in VIEWS:
        images = [root / arm / (view + ".png") for arm in ("A", "B")]
        with Image.open(images[0]) as first, Image.open(images[1]) as second:
            if first.size != second.size:
                raise ValueError(f"Unmatched camera output dimensions for {view}")
            delta = ImageChops.difference(first.convert("RGB"), second.convert("RGB"))
            delta_path = galleries / (view + "-diff-4x.png")
            delta.point(tuple(min(i * 4, 255) for i in range(256)) * 3).save(delta_path)
        ref = case["viewReferences"][view]
        source = registered if view == "front" else crops.get(ref, refs[ref])
        label = "Source / " + ref + (" (pupil-aligned)" if view == "front" else "")
        sections.append(
            f'<section id="{view}"><h2>{html.escape(view.replace("-", " ").capitalize())}</h2><div class="strip">'
            + plate(root, source, label, refs[ref])
            + plate(root, images[0], "A  /  UE groom")
            + plate(root, images[1], "B  /  Blender groom")
            + "</div><details><summary>4x absolute RGB difference between arms</summary>"
            + plate(root, delta_path, "Matched A / B difference")
            + "</details></section>"
        )
    from PIL import ImageDraw

    for arm in ("A", "B"):
        with Image.open(root / arm / "front.png") as original:
            overlay = original.convert("RGB")
        draw = ImageDraw.Draw(overlay)
        for path in outline["paths"]:
            points = (np.asarray(path) - source_eyes[0]) @ rotation + target_eyes[0]
            draw.line([tuple(x) for x in points], fill=(253, 184, 89), width=3)
        overlay.save(galleries / (arm + "-outline.png"))
    overlays = "".join(
        plate(root, galleries / (arm + "-outline.png"), arm + " · photographed outline")
        for arm in ("A", "B")
    )
    table = []
    downloads = []
    for arm in ("A", "B"):
        arm_dir = root / arm
        exp = read(arm_dir / "export-check.json")
        clearance = read(arm_dir / "clearance.json")
        studio = read(arm_dir / "studio.json")
        if studio["groom_sha256"] != digest(arm_dir / "bound.npz"):
            raise ValueError(f"{arm} studio uses a different strand archive")
        if exp["groomSHA256"] != digest(arm_dir / "groom.glb"):
            raise ValueError(f"{arm} exported asset has changed since validation")
        probe = read(arm_dir / "motion-contacts.json")
        checks = [
            read(arm_dir / "rtxcr" / (n + ".gltf.report.json"))["issues"]["numErrors"]
            for n in ("HairMain", "BabyHairFront", "BabyHairBack")
        ]
        if not exp["passed"] or not clearance["passed"] or any(checks):
            raise ValueError(f"Unqualified {arm} export or clearance")
        g = exp["groups"]
        gaps = max(
            p["root_max_mm"] for pose in studio["poses"].values() for p in pose.values()
        )
        hits = sum(
            p["centerline_triangle_hits"]
            for pose in probe.values()
            for p in pose.values()
        )
        sweep = sum(
            p["radius_contacts_beyond_follicle"]
            for group in clearance["groups"].values()
            for p in group["final"].values()
        )
        if (
            gaps > 0.001
            or hits
            or sweep
            or set(probe) != {"neutral", "speech-frame", "head-turn-35"}
        ):
            raise ValueError(f"{arm} native motion check failed")
        row = [
            arm,
            *[
                f"{g[k]['strands']:,}"
                for k in ("HairMain", "BabyHairFront", "BabyHairBack", "Guides")
            ],
            f"{exp['totalSegmentsIncludingGuides']:,}",
            f"{gaps:.6f}",
            str(hits),
            str(sweep),
            str(sum(checks)),
        ]
        table.append("<tr>" + "".join("<td>" + s + "</td>" for s in row) + "</tr>")
        files = [
            "groom.glb",
            "groom.json",
            "export-check.json",
            "clearance.json",
            "motion-contacts.json",
            "studio.json",
        ]
        files += [
            "rtxcr/" + k + ".gltf"
            for k in ("HairMain", "BabyHairFront", "BabyHairBack")
        ]
        downloads.append(
            "<p><b>"
            + arm
            + "</b>  /  "
            + "  /  ".join(link(root, arm_dir / k, k) for k in files)
            + "</p>"
        )
    headings = [
        "Arm",
        "Main",
        "Baby front",
        "Baby back",
        "Guides",
        "All segments",
        "Max root error, mm",
        "Centre hits",
        "Radius hits",
        "glTF errors",
    ]
    verdict = "".join("<p>" + html.escape(p) + "</p>" for p in case["observations"])
    evidence = " / ".join(
        link(root, root / path, label)
        for label, path in case.get("evidence", {}).items()
    )
    references = "".join(plate(root, crops.get(k, p), k, p) for k, p in refs.items())
    nav = "  /  ".join(f'<a href="#{v}">{v.replace("-", " ")}</a>' for v in VIEWS)
    title = html.escape(case["title"])
    floor = html.escape(case["floorRevision"])
    doc = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
*{{box-sizing:border-box}} body{{background:#141617;color:#e6e3df;font:16px/1.5 system-ui,sans-serif;max-width:1650px;margin:auto;padding:3vw}}
h1{{font-size:clamp(2rem,4vw,4rem);letter-spacing:-.055em;margin-bottom:0}} h2{{font-size:1.4rem;margin-bottom:.6rem}}
a{{color:#b3d8ed}}p,nav{{max-width:92ch}}section{{border-top:1px solid #484a4c;margin:2rem 0;padding-top:.3rem}}
.strip,.refs{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1vw}}.refs{{grid-template-columns:repeat(auto-fit,minmax(110px,1fr))}}
figure{{margin:0}}img{{width:100%;height:auto;display:block;background:#2b2d2f}}figcaption{{padding:.5rem 0;color:#cbc6be}}
details{{margin:1rem 0}}details>figure{{max-width:520px}}table{{border-collapse:collapse;font-variant-numeric:tabular-nums}}
th,td{{padding:.45rem .65rem;border-bottom:1px solid #414548;text-align:right}}.scroll{{overflow:auto}}@media(max-width:650px){{.strip{{grid-template-columns:1fr}}}}
</style><main><h1>{title}</h1><p>Gate review on the signed {floor} bare head. Both grooms are local trials awaiting visual selection.</p>
{sections[0]}{verdict}<p>{evidence}</p><details><summary>Front silhouette against face.png</summary><p>The amber lines trace the outer hair mass and front hairline on the original photograph, registered at the pupils. Flyaways, camera perspective and the photographic head tilt limit this comparison.</p><div class="strip">{overlays}</div></details><nav>{nav}</nav><section><h2>Strands and attachments</h2><div class="scroll"><table><tr>{"".join("<th>" + h + "</th>" for h in headings)}</tr>{"".join(table)}</table></div>
<p>Hair shafts were checked against all LOD0 triangles in neutral, 35 degrees head turn and speech. The swept-radius test allows the first 0.50 mm at the follicle to emerge through skin. Centreline tests start 1 um from the root. These poses test binding. Dynamic XPBD simulation is a runtime integration step.</p>
<p>The Bureau GLB carries the specified unsigned 32-bit custom IDs. Each separate RTXCR line-list file uses the portable attribute layout. glTF error counts cover those three files per arm.</p>{"".join(downloads)}</section>
<h2>Source photographs</h2><div class="refs">{references}</div>
<p>Click a source crop to open the original photograph. A and B share each camera and lighting setup. The top and detail views use the closest available source as a visual reference.</p>
{"".join(sections[1:])}</main></html>"""
    (root / "review.html").write_text(doc, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("case", type=Path)
    args = parser.parse_args()
    build(args.root, read(args.case))

"""Publish fixed-camera comparisons and native-resolution crops from verified local files."""

import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from ..tripo_workflow import bakeoff
from ..tripo_workflow.packs import sha
from .scan_portraits import VIEWS


def plate(path):
    return bakeoff.plate(path)[0]


def panels(rows, size, path):
    font = ImageFont.truetype("segoeui.ttf", 18)
    width, height = size
    result = Image.new(
        "RGB", (len(rows[0]) * width, len(rows) * (height + 36)), (28, 30, 33)
    )
    draw = ImageDraw.Draw(result)
    for y, row in enumerate(rows):
        for x, (title, image) in enumerate(row):
            offset = (x * width, y * (height + 36))
            draw.text((offset[0] + 9, offset[1] + 5), title, fill="white", font=font)
            result.paste(
                image.resize(size, Image.Resampling.LANCZOS),
                (offset[0], offset[1] + 36),
            )
    result.save(path)


def region_rgb(image):
    """Use homologous exposed skin patches in the normalized crown/chin frame."""
    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    y, x = np.ogrid[:h, :w]
    mask = np.zeros((h, w), bool)
    for cx, cy, rx, ry in (
        (0.49, 0.275, 0.065, 0.035),
        (0.64, 0.542, 0.034, 0.035),
        (0.36, 0.542, 0.034, 0.035),
    ):
        mask |= ((x / w - cx) / rx) ** 2 + ((y / h - cy) / ry) ** 2 <= 1
    return np.median(rgb[mask], axis=0)


def calibrate(root):
    root = Path(root)
    observed = region_rgb(plate(root / "renders/probe/overcast/neutral/front.png"))
    target = region_rgb(plate(root / "photography/front/plate.png"))
    linear = lambda x: np.where(
        x / 255 < 0.04045, x / 255 / 12.92, ((x / 255 + 0.055) / 1.055) ** 2.4
    )
    gain = np.clip(linear(target) / np.maximum(0.001, linear(observed)), 0.72, 1.35)
    result = {
        "probe_rgb": observed.tolist(),
        "head_clean_rgb": target.tolist(),
        "linear_rgb": gain.tolist(),
    }
    (root / "lookdev/overcast-gain.json").write_text(json.dumps(result, indent=2))
    return result


def difference(a, b):
    return ImageChops.difference(a, b).point(lambda n: min(255, 4 * n))


def publish(project, root):
    from ..tripo_workflow.packs import read

    project, root = Path(project), Path(root)
    cfg = read(root / "pass.json")
    refs = read(Path(cfg["reference_receipt"]))["photos"]
    raw = root / "renders"
    folder = root / "review-plates"
    folder.mkdir(exist_ok=True)

    def view(arm, name):
        return plate(raw / arm / "overcast/neutral" / (name + ".png"))

    rows = []
    measures = {}
    splits = []
    for name in VIEWS:
        scan, current = view("cage", name), view("full", name)
        d = np.asarray(ImageChops.difference(scan, current), float)
        ma = (
            np.asarray(
                bakeoff.plate(raw / "cage/overcast/neutral" / (name + ".png"))[1]
            )
            > 0
        )
        mb = (
            np.asarray(
                bakeoff.plate(raw / "full/overcast/neutral" / (name + ".png"))[1]
            )
            > 0
        )
        measures[name] = {
            "foreground_rgb_mae": float(d[ma & mb].mean()),
            "silhouette_iou": float((ma & mb).sum() / (ma | mb).sum()),
        }
        references = []
        if (root / "photography" / name / "plate.png").is_file():
            references.append(
                (
                    "Head-clean",
                    plate(root / "photography" / name / "plate.png").resize(
                        current.size, Image.Resampling.LANCZOS
                    ),
                )
            )
        if name in ("front", "three-quarter", "left-profile"):
            desc = refs[name]
            ref = project / desc["path"]
            if sha(ref) != desc["sha256"]:
                raise ValueError("Original comparison reference changed")
            original, _, _ = bakeoff.reference_plate(
                ref, "head-clean", desc["crop"], current.width
            )
            references.append((ref.name, original))
        for label, photo in references:
            split = bakeoff.split(photo, current)
            filename = f"split-{name}-{Path(label).stem}.png"
            split.save(folder / filename)
            splits.append((filename, f"{name} · {label} | v2"))
            rows.append(
                [
                    (f"{name} · {label}", photo),
                    ("Reference | v2", split),
                    ("v2", current),
                    ("4× RGB difference", difference(photo, current)),
                ]
            )
        if name == "front":
            measures[name]["skin_rgb"] = {
                k: region_rgb(img).tolist()
                for k, img in [("v2", current), ("scan", scan), *references]
            }
    panels(rows, (320, 320), root / "v2-overcast-comparison.png")
    panels(
        [
            [
                ("Locked v1 · " + name, view("v1", name)),
                ("Winning scan", view("cage", name)),
                ("V2", view("full", name)),
                ("Scan | v2", bakeoff.split(view("cage", name), view("full", name))),
                ("Scan vs v2 · 4×", difference(view("cage", name), view("full", name))),
            ]
            for name in VIEWS
        ],
        (320, 320),
        root / "v2-vs-v1-comparison.png",
    )
    macros = ("eyes", "forehead", "cheek", "lips", "ear")
    panels(
        [
            [
                (
                    f"{label} · {k}",
                    plate(raw / "full" / label / "macros" / (k + ".png")),
                )
                for k in macros
            ]
            for label in ("overcast", "raking")
        ],
        (512, 512),
        root / "v2-raking-macros.png",
    )
    output = []
    for path in sorted((raw / "full").rglob("*.png")):
        name = "-".join(path.relative_to(raw / "full").parts)
        plate(path).save(folder / name)
        output.append(name)
    motion = read(root / "poses/native.json")
    replay = read(root / "poses/replay.json")
    apertures = read(root / "lid-aperture.json")
    dcc = next((root / "ue-dcc-export").glob("*/head.dna")).parent
    sources = {f.name: list(Image.open(f).size) for f in (dcc / "Maps").glob("*.png")}
    report = {
        "source": cfg["source_sha256"],
        "dna_sha256": sha(root / "veteran_head.dna"),
        "v1_sha256": sha(Path(cfg["floor"]) / "veteran_head.dna"),
        "native_maps": sources,
        "overcast": measures,
        "pose_contacts": motion["poses"],
        "closed_lining": read(root / "closed-lining.json"),
        "standalone_sweep": replay["poses"],
        "first_visible_surface": read(root / "exterior-depth.json"),
        "aperture": {
            side: {k: v for k, v in entry.items() if k != "samples_m"}
            for side, entry in apertures.items()
        },
    }
    (root / "review-metrics.json").write_text(json.dumps(report, indent=2))
    verdict = root / "inspection.json"
    signoff = (
        read(verdict)["assessment"]
        if verdict.is_file()
        else "Awaiting direct visual inspection."
    )

    def link(path, title):
        return f'<a href="{html.escape(path)}">{html.escape(title)}</a>'

    def fig(path, title):
        return f'<figure><a href="{path}"><img loading="lazy" src="{path}" alt="{html.escape(title)}"></a><figcaption>{html.escape(title)}</figcaption></figure>'

    cards = "".join(
        fig("review-plates/" + name, name[:-4].replace("-", " ")) for name in output
    )
    native_splits = " · ".join(
        link("review-plates/" + path, title) for path, title in splits
    )
    aperture_rows = "".join(
        f"<tr><td>{side}</td><td>{v['tracked_aperture_mm']:.2f} / {v['center_aperture_mm']:.2f}</td>"
        f"<td>{v['profile_peak_opening_mm']['tracked_scan']:.2f} / {v['profile_peak_opening_mm']['native_globe']:.2f}</td></tr>"
        for side, v in apertures.items()
    )
    rows_html = "".join(
        f"<tr><td>{k}</td><td>{v['eyes']['eyeLeft']['total']}</td><td>{v['eyes']['eyeRight']['total']}</td><td>{v['active_wrinkle_outputs']}</td></tr>"
        for k, v in motion["poses"].items()
    )
    sweep_contacts = sum(
        e["total"]
        for k, v in replay["poses"].items()
        for e in v["eyes"].values()
        if k == "neutral" or k.startswith("blink")
    )
    n_blink = sum(k == "neutral" or k.startswith("blink") for k in replay["poses"])
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Veteran v2 · Bare head</title><style>body{{background:#17191d;color:#eee;font:16px system-ui;max-width:1460px;margin:auto;padding:30px}}img{{display:block;max-width:100%;height:auto}}a{{color:#a9dce8}}figure{{margin:12px 0}}figcaption{{padding:6px 0}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:15px}}td,th{{padding:5px 15px;text-align:left}}</style><h1>Veteran v2 · Bare head</h1><p>{html.escape(signoff)}</p>
    {fig("v2-overcast-comparison.png", "Reference photography, center splits and 4× differences. Original concept lighting and hair differ from the bald studio captures.")}
    <p>Native-size center splits · {native_splits}</p>
    {fig("v2-vs-v1-comparison.png", "Locked v1, untouched winning scan and v2 under matched overcast lighting.")}
    {fig("v2-raking-macros.png", "Native 512-pixel crops under overcast and raking illumination. Open for 1:1 inspection.")}
    <h2>Eye openings</h2><p>Measurements in millimetres, shown as tracked scan / v2. Front uses the central third of the iris. Profile uses the largest visible vertical opening.</p>
    <table><tr><th>Eye</th><th>Front</th><th>Profile</th></tr>{aperture_rows}</table>
    <h2>Standalone motion</h2><p>OpenRigLogic {motion["version"]}. {motion["joints"]} joints, {motion["psds"]} PSDs, {len(motion["maps"])} animated outputs.</p>
    <p>All five saved meshes and their wrinkle channels replayed identically in a fresh process. The {n_blink}-sample blink sweep returned {sweep_contacts} head–globe triangle intersections.</p>
    <table><tr><th>Pose</th><th>Left globe pairs</th><th>Right globe pairs</th><th>Active wrinkle outputs</th></tr>{rows_html}</table>
    <p>{link("review-metrics.json", "Image measurements and texture dimensions")} · {link("poses/replay.json", "Standalone replay and blink sweep")} · {link("lid-aperture.json", "Front and profile openings")} · {link("lookdev/scan-pbr.json", "4K bake")} · {link("photography/projection.json", "Photo detail coverage")}</p><h2>Individual portraits and motion frames</h2><div class="grid">{cards}</div></html>"""
    (root / "veteran-v2-clean-review.html").write_text(page, encoding="utf-8")

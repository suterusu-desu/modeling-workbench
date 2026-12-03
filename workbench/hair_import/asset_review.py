"""Private, registered comparisons and a machine-readable record of the actual delivery."""

import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

from ..trials import fingerprint
from .asset_pipeline import write_record
from .review import opaque, row
from .studio import VIEWS


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def highlight(root, cfg):
    if not cfg.get("highlight_box") or not cfg.get("probe_box"):
        return None
    box = np.array(cfg["highlight_box"])
    probe = np.array(cfg["probe_box"])
    local = box - probe[[0, 1, 0, 1]]
    files = {
        k: root / "optics" / k / "front.png"
        for k in ("stock", "repeat", "final", "paired")
    }
    if not files["stock"].is_file():
        return None
    if not files["paired"].is_file():
        files.pop("paired")
    arrays = {
        k: np.asarray(Image.open(p).convert("RGBA").crop(local.tolist()))
        for k, p in files.items()
    }
    valid = np.logical_and.reduce([a[:, :, 3] > 250 for a in arrays.values()])
    if cfg.get("reference_masks"):
        valid &= (
            np.asarray(
                Image.open(Path(cfg["reference_masks"]) / "front.png")
                .convert("L")
                .crop(box.tolist())
            )
            > 160
        )
    if not valid.any():
        raise ValueError(
            "The registered highlight region contains no common covered pixels"
        )
    metrics = {}
    for k, a in arrays.items():
        lum = a[:, :, :3][valid] @ np.array([0.2126, 0.7152, 0.0722])
        metrics[k] = {
            "p95_0_255": float(np.percentile(lum, 95)),
            "fraction_above_55": float((lum > 55).mean()),
        }
    with Image.open(files["stock"]) as x, Image.open(files["repeat"]) as y:
        equal = np.array_equal(np.asarray(x), np.asarray(y))
    row(
        [opaque(files[k]) for k in ("stock", "final", "paired") if k in files],
        [
            s
            for k, s in (
                ("stock", "Approved cards"),
                ("final", "Locked cards"),
                ("paired", "Paired strands"),
            )
            if k in files
        ],
    ).save(root / "plates/fringe.png")
    if not equal:
        raise ValueError("The same-seed stock render failed the pixel repeat")
    return {
        "stock_repeat_pixel_identical": equal,
        "common_pixels": int(valid.sum()),
        "luminance": metrics,
    }


def publish(root, cfg, signed):
    from PIL import ImageStat

    plates = root / "plates"
    plates.mkdir(exist_ok=True)
    photo = Path(cfg["references"])
    roles = {l["role"] for l in cfg["layers"]}
    kinds = (["cards"] if "cards" in roles else []) + (
        ["strands"] if "strands" in roles or "cards" not in roles else []
    )
    labels = {"cards": "Cards", "strands": "Strands"}
    reference = cfg.get("reference_label", "Reference")
    metrics = {}
    figures = []
    cycle = []

    def figure(path, title):
        return f'<figure><a href="{path}"><img loading="lazy" src="{path}" alt="{html.escape(title)}"></a><figcaption>{html.escape(title)}</figcaption></figure>'

    for view in VIEWS:
        ref = opaque(photo / (view + ".png"))
        raw = {k: opaque(root / "approved" / k / (view + ".png")) for k in kinds}
        final = {k: opaque(root / k / (view + ".png")) for k in kinds}
        images = [ref, *[raw[k] for k in kinds], *[final[k] for k in kinds]]
        names = [
            reference,
            *["Approved " + labels[k] for k in kinds],
            *["Locked " + labels[k] for k in kinds],
        ]
        row(images, names).save(plates / (view + ".png"))
        ds = []
        dl = []
        metrics[view] = {}
        for kind in kinds:
            for label, control in (("reference", ref), ("approved", raw[kind])):
                d = ImageChops.difference(control, final[kind])
                metrics[view][kind + "_" + label + "_rgb_mean_abs"] = float(
                    np.mean(ImageStat.Stat(d).mean)
                )
                ds.append(d)
                dl.append(labels[kind] + " vs " + label + " · absolute RGB")
        row(ds, dl).save(plates / (view + "-diff.png"))
        preview = row([ref, *final.values()], [reference, *[labels[k] for k in kinds]])
        preview.thumbnail((960, 400), Image.Resampling.LANCZOS)
        cycle.append(preview)
        figures.append(
            figure("plates/" + view + ".png", view + " · original pixels")
            + f'<a href="plates/{view}-diff.png">Absolute pixel differences</a>'
        )
    cycle[0].save(
        plates / "turnaround.webp",
        save_all=True,
        append_images=cycle[1:],
        duration=780,
        loop=0,
        lossless=True,
    )
    if cfg.get("macro_box"):
        images = [opaque(photo / "front.png").crop(cfg["macro_box"])] + [
            opaque(root / "detail" / k / "front.png") for k in kinds
        ]
        row(images, [reference, *[labels[k] for k in kinds]]).save(
            plates / "part-and-fringe.png"
        )
        figures.insert(
            0,
            figure("plates/part-and-fringe.png", "Part and fringe · native lens crop"),
        )
    shine = highlight(root, cfg) if "cards" in roles else None
    source = read(root / "geometry/objects.json")
    qualified = read(root / "qualified/objects.json")
    parts = {
        name: {
            "role": row_["role"],
            "source": source[name].get("curves", source[name].get("triangles")),
            "qualified": row_.get("curves", row_.get("triangles")),
        }
        for name, row_ in qualified.items()
        if name != "protected"
    }
    checks = read(root / "pose-clearance.json")
    poses = {}
    for k in cfg["poses"]:
        poses[k] = {
            key: sum(item[k].get(key, 0) for item in checks.values())
            for key in (
                "card_skin_pairs",
                "native_root_exits",
                "radius_contacts_after_emergence",
                "shaft_contacts",
                "affected_curves",
            )
        }
    assets = read(root / "export.json")["files"]
    result = {
        **signed,
        "actor": cfg.get("display_name", "Artist hair"),
        "route": "imported artist cards and grooms",
        "dna_sha256": cfg.get("dna_sha256"),
        "artist_sources": {
            str(p): fingerprint(p)
            for p in dict.fromkeys(
                [cfg["actor"]]
                + [layer["source"] for layer in cfg["layers"] if "source" in layer]
            )
        },
        "reference_images": {
            view: fingerprint(photo / (view + ".png")) for view in VIEWS
        },
        "reference_masks": {
            view: fingerprint(mask)
            for view in VIEWS
            if (mask := Path(cfg["reference_masks"]) / (view + ".png")).is_file()
        }
        if cfg.get("reference_masks")
        else {},
        "views": list(VIEWS),
        "objects": parts,
        "clearance": poses,
        "optical_control": shine,
        "pixel_comparisons": metrics,
        "package_files": assets,
        "observations": cfg.get("observations", []),
        "render_receipts": {
            str(p.relative_to(root).as_posix()): read(p)
            for base in [*kinds, "approved", "detail", "optics"]
            for p in (root / base).rglob("render.json")
        },
    }
    rows = "".join(
        f"<tr><th>{html.escape(k)}</th>"
        + "".join(
            f"<td>{v[key]:,}</td>"
            for key in (
                "card_skin_pairs",
                "native_root_exits",
                "shaft_contacts",
                "radius_contacts_after_emergence",
            )
        )
        + "</tr>"
        for k, v in poses.items()
    )
    info = "".join(f"<p>{html.escape(x)}</p>" for x in result["observations"])
    if shine:
        measures = shine["luminance"]
        opt = "".join(
            f"<tr><th>{label}</th><td>{measures[k]['p95_0_255']:.1f}</td><td>{100 * measures[k]['fraction_above_55']:.1f}%</td></tr>"
            for k, label in (
                ("stock", "Approved cards"),
                ("final", "Locked cards"),
                ("paired", "Paired strands"),
            )
            if k in measures
        )
        info += figure("plates/fringe.png", "Upper fringe · same camera and seed")
        info += (
            "<table><tr><th>Fringe</th><th>Luminance p95 / 255</th><th>Pixels above 55 / 255</th></tr>"
            + opt
            + "</table><p>The second stock exposure reproduced every pixel.</p>"
        )
    links = [
        ("artist-editable.blend", "Editable Blender scene"),
        ("pose-clearance.json", "Per-object pose checks"),
        ("canonical.json", "Lock manifest"),
    ]
    for name, label in (
        ("hair-cards.glb", "Card mesh"),
        ("groom.glb", "Bureau strands"),
        ("groom.json", "Strand manifest"),
        ("card-readback.json", "Card tangent check"),
        ("lss-readback.json", "RTXCR readback"),
    ):
        if name in assets:
            links.append(("deployment/" + name, label))
    listing = " · ".join(f'<a href="{a}">{b}</a>' for a, b in links)
    objrows = "".join(
        f"<tr><th>{html.escape(name)}</th><td>{d['source']:,}</td><td>{d['qualified']:,}</td></tr>"
        for name, d in parts.items()
    )
    title = html.escape(result["actor"])
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} | Hair review</title><style>body{{max-width:1050px;margin:2rem auto;padding:0 1rem;color:#272825;background:#faf9f5;font:16px/1.55 system-ui}}h1,h2{{line-height:1.2}}a{{color:#125466}}figure{{margin:1.4rem 0 .25rem}}img{{display:block;max-width:100%;height:auto}}table{{border-collapse:collapse;margin:1rem 0}}th,td{{text-align:left;padding:.4rem .95rem .4rem 0;border-bottom:1px solid #ccc}}figcaption{{color:#424640}}</style>
<h1>{title}</h1><p>{listing}</p>{figure("plates/turnaround.webp", "Six locked camera positions")}<h2>Fringe and silhouette</h2>{info}
<h2>Six-view comparison</h2><p>Open a plate for its native pixels. The approved and locked renders share camera, studio light, exposure and seed. Reference photographs retain their original lighting.</p>{"".join(figures)}
<h2>Pose clearance</h2><table><tr><th>Pose</th><th>Card intersections</th><th>Follicle exits</th><th>Shaft re-entry</th><th>Radius contacts after emergence</th></tr>{rows}</table><p>The contact test permits the first continuous seating of each artist follicle in the skin. It checks the tapered shaft against the head and pinnae after emergence.</p>
<h2>Editable layers and deployment</h2><table><tr><th>Object</th><th>Imported</th><th>Qualified</th></tr>{objrows}</table>
<p>Counts are triangles for cards and curves for grooms. The scene keeps the source geometry beneath reversible clearance modifiers. Card clipping can add triangles along a contact boundary.</p></html>"""
    (root / "review.html").write_text(page, encoding="utf8")
    result["review_sha256"] = fingerprint(root / "review.html")
    write_record(root / "canonical.json", result)
    return {
        "review": "review.html",
        "manifest": "canonical.json",
        "views": list(VIEWS),
        "device": "CPU",
    }

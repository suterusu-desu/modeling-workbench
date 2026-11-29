"""Native photographic comparisons and isolated-fiber appearance measurements."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .appearance import features
from .gallery import publish_gallery
from .photography import MACROS, MATCHED, POSES, RIMS, read
from .review import panel


def guide_sections(folder):
    views = [
        (n.replace("-", " ").title(), "refinement-views/" + n + ".png")
        for n in (
            "face",
            "left",
            "right",
            "back",
            "front-left",
            "front-right",
            "back-three-quarter",
        )
    ]
    sections = [
        ("Guide comparison against the approved floor", views),
        (
            "Held-out silhouette changes",
            [
                (
                    name.replace("-", " ").title() + " · green gained, red lost",
                    "refinement-views/" + name + "-classification-change.png",
                )
                for name in ("front-left", "front-right", "back-three-quarter")
            ],
        ),
        (
            "Refined sections",
            [
                ("Top", "locks-falsecolor-top.png"),
                ("Left", "locks-falsecolor-left.png"),
                ("Rear", "locks-falsecolor-back.png"),
            ],
        ),
        (
            "Face-framing wisps",
            [
                (
                    "Original, Gate 1 and refined traces",
                    "fringe-final/photo-wisps-before-after.png",
                )
            ],
        ),
    ]
    return [
        (
            title,
            [(caption, file) for caption, file in items if (folder / file).is_file()],
        )
        for title, items in sections
    ]


def publish_guides(folder, gate):
    summary = (
        f"{gate['lock_count']} editable guides and {gate['traced_wisps']} face-framing wisps. "
        + (
            "All three held-out views improved in silhouette and orientation."
            if gate["qualified"]
            else "The held-out gate is open. Strand synthesis is on hold."
        )
    )
    for name, row in gate["heldout"].items():
        before, after = row["before"], row["after"]
        summary += (
            f" {name.capitalize()} silhouette IoU {before['iou']:.5f} → {after['iou']:.5f}, "
            f"orientation error {before['orientation_deg']:.2f}° → {after['orientation_deg']:.2f}°."
        )
    publish_gallery(
        folder,
        guide_sections(folder),
        summary,
        title="Guide refinement · pre-synthesis review",
        basename="guide-review",
    )


def publish(folder, cache):
    folder, cache = Path(folder), Path(cache)
    spec = read(folder / "case.json")
    evidence = read(cache / "photography.json")
    groups = []
    pairs = []
    edges = []
    physical = {}
    for name in (*MATCHED, *RIMS):
        render = Image.open(folder / (name + ".png")).convert("RGB")
        alpha = Image.open(cache / (name + "-alpha.png")).getchannel("A")
        pixels = np.asarray(render)
        measurement = features(pixels, np.asarray(alpha) > 245)
        core = np.array(measurement["core_srgb"])
        physical[name] = {
            "appearance": measurement,
            "valley_mean_srgb": float(np.mean(measurement["valley_srgb"])),
            "core_red_minus_blue": float(core[0] - core[2]),
        }
        if name not in MATCHED:
            continue
        ref = MATCHED[name]
        box = tuple(evidence["frames"][name]["source_box"])
        source = Image.open(spec["references"][ref]).convert("RGB").crop(box)
        current = render.resize(source.size, Image.Resampling.LANCZOS)
        split = current.copy()
        half = source.width // 2
        split.paste(source.crop((0, 0, half, source.height)))
        mask = np.asarray(alpha.resize(source.size, Image.Resampling.BOX)) > 127
        truth = (
            np.asarray(
                Image.open(folder / "refs" / (ref + "_mask.png")).convert("L").crop(box)
            )
            > 127
        )
        union = truth | mask
        diff = np.full((*truth.shape, 3), 30, dtype=np.uint8)
        diff[mask & truth] = [128, 128, 128]
        diff[mask & ~truth] = [81, 158, 235]
        diff[truth & ~mask] = [240, 148, 56]
        physical[name]["photo_native_hair_iou"] = float(
            (mask & truth).sum() / max(1, union.sum())
        )
        filename = name + "-comparison.png"
        panel(
            folder / filename,
            [source, current, split, Image.fromarray(diff)],
            ["Photograph", "Cycles", "Center split", "Hair overlap"],
        )
        pairs.append((name.replace("-", " ").title() + " · source pixels", filename))
        edges.append((name.replace("-", " ").title(), name + ".png"))
    groups.append(("Reference, render, center split and silhouette difference", pairs))
    groups.append(("Studio portraits", [*edges, ("Crown and part", "top-part.png")]))
    rim_photos = [(name.replace("-", " ").title(), name + ".png") for name in RIMS]
    if spec.get("rim_reference"):
        with Image.open(spec["rim_reference"]) as im:
            im.convert("RGB").save(folder / "rim-reference.png")
        rim_photos.insert(0, ("Architectural lighting reference", "rim-reference.png"))
    groups.append(("Architectural rim light", rim_photos))
    groups.append(
        (
            "Native detail",
            [
                (k.replace("macro-", "").replace("-", " ").title(), k + ".png")
                for k in MACROS
            ],
        )
    )
    groups.append(
        (
            "Native DNA motion",
            [(k.replace("-", " ").title(), k + ".png") for k in POSES],
        )
    )
    groups.extend(guide_sections(folder))
    report = {
        "photography": evidence,
        "measurements": physical,
        "bound_sha256": read(folder / "synthesis.json")["bound_sha256"],
    }
    (folder / "render-check.json").write_text(json.dumps(report, indent=2))
    g = read(folder / "synthesis.json")
    valley = physical["front"]["valley_mean_srgb"]
    rim_rgb = physical["rim-front"]["appearance"]["core_srgb"]
    summary = (
        f"{sum(g['layers'].values()):,} render curves · {g['guides']:,} simulation guides. "
        f"Front dark valleys average {valley:.1f}/255. The rim-lit core measures {rim_rgb[0]:.0f}/{rim_rgb[1]:.0f}/{rim_rgb[2]:.0f} sRGB. "
        "Select a photograph to inspect it at native resolution. Gray marks shared hair coverage, orange the reference only, and blue the render only."
    )
    notes = folder / "visual-review.json"
    if notes.exists():
        audit = read(notes)
        if audit.get("bound_sha256") == report["bound_sha256"]:
            summary += " " + " ".join(audit.get("observations", []))
    publish_gallery(folder, groups, summary)
    return {
        "stage": "render",
        "views": len(evidence["frames"]),
        "review": "review.html",
    }

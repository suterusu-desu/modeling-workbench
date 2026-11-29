"""Native photographic comparisons and isolated-fiber appearance measurements."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .appearance import features
from .fields import orientation_field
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
    from .pipeline import authorized_guides

    status = "All three held-out views improved in silhouette and orientation."
    if not gate["qualified"]:
        status = (
            "The owner accepted the frozen guide silhouette exception for strand evaluation."
            if authorized_guides(folder, gate)
            else "The held-out gate is open. Strand synthesis is on hold."
        )
    summary = (
        f"{gate['lock_count']} editable guides and {gate['traced_wisps']} face-framing wisps. "
        + status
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


def compare_control(folder):
    control = folder / "review-control.json"
    if not control.exists():
        return []
    spec = read(control)
    root = (folder / spec["folder"]).resolve(strict=True)
    if not root.is_relative_to(folder.resolve()):
        raise ValueError("Control proofs must be inside this trial")
    items = []
    for view, box in spec["views"].items():
        if view not in (*MATCHED, "top-part"):
            raise ValueError("Unknown control view")
        with (
            Image.open(root / (view + ".png")) as source,
            Image.open(folder / (view + ".png")) as final,
        ):
            if source.size != final.size:
                raise ValueError("Control and candidate crops must share a native grid")
            out = "correction-" + view + ".png"
            panel(
                folder / out,
                [source.convert("RGB").crop(box), final.convert("RGB").crop(box)],
                ["First strand trial", "Gate 2"],
            )
            items.append((view.replace("-", " ").title(), out))
    return [("Construction corrections at native resolution", items)]


def publish(folder, cache):
    folder, cache = Path(folder), Path(cache)
    spec = read(folder / "case.json")
    evidence = read(cache / "photography.json")
    cameras = read(folder / "cameras.json") | read(folder / "cameras-heldout.json")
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
        with Image.open(folder / "refs" / (ref + "_mask.png")) as im:
            ground = im.convert("L")
            truth = np.asarray(ground.crop(box)) > 127
            missed_outside = int((np.asarray(ground) > 127).sum() - truth.sum())
        physical[name]["source_mask_outside_crop_px"] = missed_outside
        physical[name]["fiber_border_px"] = int(
            mask[0].sum() + mask[-1].sum() + mask[1:-1, 0].sum() + mask[1:-1, -1].sum()
        )
        width = cameras[ref]["head_window"]["width"]
        target_angle, target_conf = orientation_field(np.asarray(source), truth, width)
        actual_angle, actual_conf = orientation_field(np.asarray(current), mask, width)
        support = (target_conf > 0.12) & (actual_conf > 0.12) & truth & mask
        error = np.abs((actual_angle - target_angle + np.pi / 2) % np.pi - np.pi / 2)
        physical[name]["median_visible_flow_error_deg"] = (
            float(np.rad2deg(np.median(error[support]))) if np.any(support) else None
        )
        physical[name]["visible_flow_pixels"] = int(support.sum())
        union = truth | mask
        diff = np.full((*truth.shape, 3), 30, dtype=np.uint8)
        diff[mask & truth] = [128, 128, 128]
        diff[mask & ~truth] = [81, 158, 235]
        diff[truth & ~mask] = [240, 148, 56]
        physical[name]["photo_native_hair_iou"] = float(
            (mask & truth).sum() / max(1, union.sum() + missed_outside)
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
    groups.extend(compare_control(folder))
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
    guide = read(folder / "refinement-report.json")
    table = [
        [
            "Camera",
            "Reference set",
            "Guide IoU",
            "Strand IoU",
            "Flow error",
            "Valley sRGB",
            "Core sRGB",
        ]
    ]

    def triplet(value):
        return "/".join(f"{v:.0f}" for v in value)

    for name, ref in MATCHED.items():
        physical_view = physical[name]
        stage = "heldout" if ref in guide["heldout"] else "training"
        source = guide[stage][ref]["after"]["iou"]
        observed = physical_view["appearance"]
        table.append(
            [
                name,
                "Held-out" if stage == "heldout" else "Fit",
                f"{source:.4f}",
                f"{physical_view['photo_native_hair_iou']:.4f}",
                f"{physical_view['median_visible_flow_error_deg']:.1f}°"
                if physical_view["visible_flow_pixels"]
                else "—",
                triplet(observed["valley_srgb"]),
                triplet(observed["core_srgb"]),
            ]
        )
    for name in RIMS:
        observed = physical[name]["appearance"]
        table.append(
            [
                name,
                "Architectural rim",
                "—",
                "—",
                "—",
                triplet(observed["valley_srgb"]),
                triplet(observed["core_srgb"]),
            ]
        )
    publish_gallery(folder, groups, summary, table=table)
    return {
        "stage": "render",
        "views": len(evidence["frames"]),
        "review": "review.html",
    }

"""Render the two editable ribbon outputs on one set of native cameras."""

import argparse
from html import escape
from pathlib import Path

import numpy as np

from ..strand_lss import json_file
from ..trials import fingerprint, run_native

ARMS = {"cards": "cards.blend", "lss": "full-head.blend"}
LABELS = ("Roll 02", "A  |  Layered cards", "B  |  LSS strands")


def draw(root, arm, stage, view, samples, threads):
    import bpy

    from .full_studio import render

    root = Path(root)
    roles = {"root cap", "ribbon" if arm == "cards" else "fibres"}
    names = [
        o.name
        for o in bpy.context.scene.objects
        if o.get("scalp_role") in roles and not o.hide_render
    ]
    if len(names) != 5:
        raise ValueError(
            f"{arm} requires four visible layers and the root cap; found {names}"
        )
    render(
        root,
        stage,
        [view],
        int(threads),
        int(samples),
        layers=names,
        output=root / ("arm-" + arm),
        preserve_alpha=True,
    )


def capture(root, arm, stage, samples, threads, views=None):
    from .registration import read

    root = Path(root)
    scene = root / ARMS[arm]
    sha = fingerprint(scene)
    cameras = read(read(root / "case.json")["camera_file"])
    for view in views or cameras:
        image = root / ("arm-" + arm) / stage / (view + ".png")
        receipt = image.with_suffix(".json")
        if image.exists() and receipt.exists():
            row = read(receipt)
            if (
                row["blend_sha256"] == sha
                and row["samples"] == samples
                and row["image_sha256"] == fingerprint(image)
                and row["camera"] == cameras[view]
            ):
                continue
        print(arm, stage, view, samples, flush=True)
        run_native(
            scene,
            "from workbench.hair_engine.ribbon_comparison import draw;draw(*sys.argv[sys.argv.index('--')+1:])",
            [root, arm, stage, view, samples, threads],
            threads=threads,
            timeout=1200,
        )


def publish(root):
    import cv2

    from .canopy_review import matte, open_rgb, strand_metrics, triptych
    from .layered_review import crown
    from .registration import photo_mask, read

    root = Path(root)
    case, plan = read(root / "case.json"), read(root / "review-recipe.json")
    cams = read(case["camera_file"])
    plates = root / "plates"
    plates.mkdir(exist_ok=True)
    studio = {}
    for arm, path in ARMS.items():
        dest = root / (arm + "-studio.json")
        run_native(
            root / path,
            "from workbench.hair_engine.native_candidate_scene import studio_witness;studio_witness(sys.argv[-1])",
            [dest],
            threads=2,
            timeout=120,
        )
        studio[arm] = read(dest)
    if studio["cards"] != studio["lss"]:
        raise ValueError("The native actor, shot or lighting differs between arms")
    hashes = {arm: fingerprint(root / path) for arm, path in ARMS.items()}
    card_gate = read(root / "card-clearance.json")
    bound_gate = read(root / "posed-geometry.json")
    native = read(root / "native-parity.json")
    exchange = read(root / "exchange-parity.json")
    if not (
        card_gate["passed"]
        and bound_gate["passed"]
        and card_gate["scene_sha256"] == hashes["cards"]
        and card_gate["rig_sha256"]
        == read(root / "cards.json")["rig_sha256"]
        == fingerprint(root / "ribbon-rig.npz")
        and native["blend_sha256"] == exchange["native_blend_sha256"] == hashes["lss"]
        and bound_gate["bound_sha256"]
        == native["bound_sha256"]
        == exchange["bound_sha256"]
    ):
        raise ValueError(
            "Both native solutions must match the qualified card, cap and strand geometry"
        )
    metrics = {}
    files = []

    def plate(name, frames, labels=LABELS):
        dest = plates / (name + ".png")
        triptych(frames, labels).save(dest)
        files.append(dest.relative_to(root).as_posix())

    for view, cam in cams.items():
        photo = Path(case["haired"]) / (view + ".png")
        target = open_rgb(photo)
        _, mask = photo_mask(photo)
        frames = [target]
        differences, overlays = [target], [target]
        metrics[view] = {}
        for arm in ARMS:
            base = root / ("arm-" + arm)
            for stage, n in (("renders", 384), ("matte", 64)):
                image = base / stage / (view + ".png")
                row = read(image.with_suffix(".json"))
                if not (
                    row["image_sha256"] == fingerprint(image)
                    and row["blend_sha256"] == hashes[arm]
                    and row["camera"] == cam
                    and row["device"] == "CPU"
                    and row["samples"] == n
                    and row["seed"] == 707
                    and row["filter_width"] == 0.75
                    and not row["denoised"]
                ):
                    raise ValueError(f"Native comparison mismatch in {image}")
            rgb = open_rgb(base / "renders" / (view + ".png"))
            occupied = matte(base / "matte" / (view + ".png"))
            delta = cv2.absdiff(rgb, target)
            domain = mask | occupied
            diff = np.zeros_like(rgb)
            diff[domain] = np.clip(4 * delta[domain].astype("u2"), 0, 255)
            overlay = np.zeros_like(rgb)
            overlay[mask & occupied] = (60, 160, 90)
            overlay[mask & ~occupied] = (230, 70, 65)
            overlay[occupied & ~mask] = (200, 70, 185)
            frames.append(rgb)
            differences.append(diff)
            overlays.append(overlay)
            metrics[view][arm] = {
                **strand_metrics(target, rgb, mask, occupied),
                "target_crown_y": crown(mask),
                "render_crown_y": crown(occupied),
                "mean_absolute_rgb_error_on_union": float(delta[domain].mean()),
            }
        plate(view, frames)
        plate(
            view + "-difference",
            differences,
            ("Roll 02", "Cards  |  4x RGB difference", "LSS  |  4x RGB difference"),
        )
        plate(
            view + "-coverage",
            overlays,
            ("Roll 02", "Cards  |  coverage", "LSS  |  coverage"),
        )
        for name, (l, t, r, b) in plan["regions"].get(view, {}).items():
            plate(name, [img[t:b, l:r] for img in frames])
    json_file(
        root / "comparison.json",
        {
            "rig_sha256": fingerprint(root / "ribbon-rig.npz"),
            "scene_sha256": hashes,
            "owner_accepted": False,
            "views": metrics,
        },
    )

    def link(path):
        return f'<a href="{escape(path)}">{escape(Path(path).stem)}</a>'

    def figure(path):
        return f'<figure><figcaption>{escape(Path(path).stem)}</figcaption><a href="{path}"><img loading="lazy" src="{path}"></a></figure>'

    details = [p for p in files if p.endswith(("-coverage.png", "-difference.png"))]
    evidence = (
        "comparison.json",
        "card-clearance.json",
        "posed-geometry.json",
        "native-parity.json",
        "optics-ab.json",
        "exchange-parity.json",
        "atlas/atlas.json",
        "quarantine.json",
        "lock-sections.json",
        "optics/part-and-fringe-comparison.png",
        "optics/right-temple-comparison.png",
        "cards.blend",
        "full-head.blend",
        "groom.glb",
    )
    page = (
        '<!doctype html><meta charset="utf-8"><title>Shared ribbon rig</title>'
        "<style>body{background:#17191c;color:#eee;font:16px system-ui;max-width:1960px;margin:2rem auto;padding:0 1rem}"
        "img{max-width:100%;height:auto}figure{margin:1rem 0}a{color:#a7d8f0}p{max-width:85ch}</style>"
        "<h1>Shared ribbon rig</h1><p>Both native outputs share the four strip layers, scalp cap, head, cameras and lighting. The original reference has its own baked lighting. Open any plate to inspect native pixels.</p>"
        + "".join("<p>" + escape(s) + "</p>" for s in plan.get("observations", []))
        + "".join(figure(p) for p in files if p not in details)
        + "<details><summary>Coverage and 4× RGB differences</summary><p>Green shows overlap, red shows missing hair, and magenta shows excess.</p>"
        + "".join(figure(p) for p in details)
        + "</details><p>"
        + " · ".join(link(p) for p in evidence if (root / p).exists())
        + "</p>"
    )
    (root / "review.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("operation", choices=("publish", "cards", "lss"))
    p.add_argument("--stage", choices=("renders", "matte", "probe"), default="renders")
    p.add_argument("--samples", type=int, default=384)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--views", nargs="+")
    a = p.parse_args()
    if a.operation == "publish":
        publish(a.root)
    else:
        capture(a.root, a.operation, a.stage, a.samples, a.threads, a.views)

"""Publish proof plates at the photographic pixel size with explicit geometry and motion results."""

import html
import os
from pathlib import Path

from ..tripo_workflow import packs


def publish(root, findings):
    root = Path(root)
    cfg = packs.read(root / "pass.json")
    scan = Path(cfg["locked_audit"])
    inputs = packs.read(scan / "submission.json")
    photos = Path(inputs["photos"])
    cameras = packs.read(scan / "studio-cameras.json")
    motion = packs.read(root / "performance-clearance.json")
    if set(motion) != {str(i) for i in range(375)}:
        raise ValueError("Expected every performance frame, 0 through 374")
    contacts = [int(i) for i, r in motion.items() if any(r["exterior_contacts_lr"])]
    peaks = [
        max(r["exterior_contacts_lr"][i] for r in motion.values()) for i in range(2)
    ]
    rows = packs.read(root / "landmark-residuals.json")
    raw = packs.read(scan / "landmark-residuals.json")
    jaws = {
        v: {s: j["pass_gate"] for s, j in row["jaw_smoothness"].items()}
        for v, row in rows.items()
    }
    fails = [
        (v, s)
        for v, result in jaws.items()
        for s, passed in result.items()
        if not passed
    ]
    gate = {
        "frames": len(motion),
        "contact_frames": sorted(contacts),
        "maximum_exterior_contacts_lr": peaks,
        "jaw_failures": fails,
        "scan_sha256": inputs["sha256"],
        "dna_sha256": packs.sha(root / "veteran_head.dna"),
        "camera_sha256": packs.sha(scan / "studio-cameras.json"),
        "observations": findings,
    }
    packs.write(root / "bare-head-gate.json", gate)

    def url(path):
        return html.escape(os.path.relpath(path, root).replace(os.sep, "/"), quote=True)

    def link(path, title):
        return f'<a href="{url(path)}">{html.escape(title)}</a>'

    def figure(path, title):
        return f'<figure><a href="{url(path)}"><img loading="lazy" src="{url(path)}" alt="{html.escape(title)}"></a><figcaption>{html.escape(title)}</figcaption></figure>'

    body = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Veteran · Roll 03 bare head</title>',
        "<style>body{max-width:1640px;margin:32px auto;padding:0 20px;background:#1d2126;color:#eee;font:16px/1.45 system-ui}a{color:#a2d8fc}h2{margin-top:2em}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}figure{margin:0}img{max-width:100%}figcaption{font-size:14px}table{border-collapse:collapse}td,th{padding:7px 12px;border-bottom:1px solid #454a50;text-align:left}p{max-width:100ch}</style>",
        "<h1>Veteran · Roll 03 bare head</h1>",
        "<p>One UE 5.8 Identity solve from the new four-view Studio scan. The two three-quarter photographs were held out from generation. All six cameras were frozen on the scan. The rear camera inherits the frontal calibration through a 180° orbit.</p>",
        f"<p>Exterior lid contacts occurred on <b>{len(contacts)} of 375 frames</b>. Maximum left and right triangle-pair counts were {peaks[0]} and {peaks[1]}. The jaw test flagged <b>{len(fails)} visible traces</b>.</p>",
        "<ul>" + "".join("<li>" + html.escape(f) + "</li>" for f in findings) + "</ul>",
        figure(
            root / "four-view.png",
            "Front, left, right and back at the native reference resolution",
        ),
        "<h2>Photographic measurements</h2><p>Signed vertical distances are rendered minus photographed coordinates, in native pixels. A positive value is lower in the image. Hand landmarks have approximately 1–3 px uncertainty. Profiles show the near side. Rear facial stations are occluded.</p>",
        "<table><tr><th>View</th><th>Scan silhouette IoU</th><th>UE silhouette IoU</th><th>UE chin Δy (px)</th><th>UE lip seam Δy (px)</th><th>Jaw smoothness</th></tr>",
    ]
    for v, row in rows.items():

        def dy(k, row=row):
            return (
                f"{row['stations'][k]['dy_px']:+.2f}" if k in row["stations"] else "—"
            )

        jaw = (
            " / ".join("pass" if p else "hold" for p in jaws[v].values()) or "occluded"
        )
        body.append(
            f"<tr><td>{v}</td><td>{raw[v]['silhouette_iou']:.3f}</td><td>{row['silhouette_iou']:.3f}</td><td>{dy('chin')}</td><td>{dy('lip_seam')}</td><td>{jaw}</td></tr>"
        )
    body += [
        "</table><p>Red traces the photograph, cyan traces the render, and white marks overlap. Ghosts blend the full pair equally. Each linked crop opens at its native size.</p>"
    ]
    for v in cameras:
        body += [
            f'<h2>{html.escape(v.title())}</h2><div class="grid">',
            figure(photos / (v + ".png"), "Locked photograph"),
            figure(
                scan / "renders" / (v + ".png"),
                "Untouched scan, diffuse inspection light",
            ),
            figure(root / "renders" / (v + ".png"), "UE conform, transferred skin"),
        ]
        for suffix, title in [
            ("contour-overlay", "Dual contour"),
            ("ghost-overlay", "50/50 ghost"),
            ("diff-4x", "4× RGB difference"),
        ]:
            body.append(figure(root / "plates" / f"{v}-{suffix}.png", title))
        body.append(
            '</div><details><summary>Native crops and scan controls</summary><div class="grid">'
        )
        expanded = root / "overscan" / (v + ".png")
        if expanded.is_file():
            body.append(
                figure(expanded, "Full crown · same camera with extended canvas")
            )
        for key in rows[v]["boxes"]:
            body.append(
                figure(
                    root / "plates" / f"{v}-{key}-ghost-overlay.png",
                    key + " · 50/50 ghost",
                )
            )
        for suffix in ("contour-overlay", "ghost-overlay"):
            body.append(
                figure(
                    scan / "plates" / f"{v}-{suffix}.png", "Untouched scan · " + suffix
                )
            )
        body.append("</div></details>")
    evidence = [
        (root / "bare-head-gate.json", "Gate results"),
        (
            root / "landmark-residuals.json",
            "UE landmarks, jaw traces and curve distances",
        ),
        (scan / "landmark-residuals.json", "Native scan residuals"),
        (
            scan / "upper-face-registration.json",
            "Upper-face anchors and camera residuals",
        ),
        (root / "performance-clearance.json", "375-frame contact sweep"),
        (root / "skin-color.json", "Rendered complexion samples"),
        (root / "solve-ue.json", "Identity solve"),
        (root / "rest-fit.json", "Standalone DNA provenance"),
        (root / "input/tracking-active.png", "Active UE tracking curves"),
        (scan / "native.glb", "Untouched Studio GLB"),
        (root / "veteran_head.dna", "Native Veteran DNA"),
    ]
    if (root / "bounded-orbit.json").is_file():
        orbit = packs.read(root / "bounded-orbit.json")
        evidence += [
            (root / "bounded-orbit.json", "Orbital adjustment by surface"),
            (Path(orbit["source_dna"]), "Original UE auto-rig DNA"),
            (
                root / "native-control/performance-clearance.json",
                "Original UE motion sweep",
            ),
            (
                root / "eye-clearance-audit.json",
                "Exterior and internal socket measurements",
            ),
            (root / "poses/replay.json", "Independent standalone pose replay"),
        ]
    missing = [str(p) for p, _ in evidence if not p.is_file()]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    body += [
        "<h2>Receipts</h2><p>"
        + " · ".join(link(p, t) for p, t in evidence)
        + "</p></html>"
    ]
    (root / "review.html").write_text("".join(body), encoding="utf8")
    return gate

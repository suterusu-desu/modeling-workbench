"""Publish the inspected native performance, portrait comparisons and reproducible measurements."""

import html
import json
from pathlib import Path
from urllib.parse import quote

from ..portrait_parity import compare


def publish(root, subject, dna, *, appearance=None, filename=None):
    root = Path(root).resolve()
    filename = filename or root.name + "-review.html"
    if Path(filename).name != filename or not filename.endswith(".html"):
        raise ValueError("Expected a local HTML review filename")
    page = root.parent / filename

    def read(name):
        return json.loads((root / name).read_text())

    def url(path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        return quote(path.relative_to(page.parent).as_posix(), safe="/")

    def fig(path, label):
        link = url(path)
        return f'<figure><a href="{link}"><img loading="lazy" src="{link}" alt="{html.escape(label)}"></a><figcaption>{html.escape(label)}</figcaption></figure>'

    def gallery(title, rows):
        return (
            "<h3>"
            + html.escape(title)
            + '</h3><div class="row">'
            + "".join(fig(p, s) for p, s in rows)
            + "</div>"
        )

    def video(path, label):
        return f'<figure><video controls preload="metadata" playsinline src="{url(path)}"></video><figcaption>{label}</figcaption></figure>'

    name = html.escape(subject)
    replay = read("native-replay.json")
    version = html.escape(replay.get("runtime", "unreported"))
    sections = [
        f'<h1>{name}</h1><p>Canonical MetaHuman head · LOD0 · OpenRigLogic {version}</p><nav><a href="#performance">Performance</a><a href="#parity">Neutral likeness</a><a href="#macros">Eye and beard detail</a><a href="#data">Measurements</a></nav>'
    ]
    movies = read("movies.json")
    rig = read("rig-verification/evaluation.json")
    bake = read("bake.json")
    optics = read("native-optics.json")
    groom = (
        json.loads((Path(appearance) / "groom.json").read_text())
        if appearance
        else read("groom.json")
    )
    contacts = read("poses/poses.json")["contacts"]["40"]
    fingerprints = {
        replay["dna_sha256"],
        rig["sha256"],
        bake["dna_sha256"],
        optics["sha256"],
    }
    if len(fingerprints) != 1:
        raise ValueError("Review inputs describe different rig revisions")
    if (
        replay["frames"] != 375
        or any(movies[v]["frames"] != 375 for v in ("front", "three-quarter"))
        or replay["blender_loaded"]
    ):
        raise ValueError(
            "Expected two complete synchronized reels and an independent replay"
        )
    if (root / "concept-comparison.json").is_file():
        from .portrait_review import panels

        sections.extend(panels(root, gallery, url))
    elif (root / "identity-measures.json").is_file():
        from .identity_review import panels

        sections.extend(panels(root, gallery, url))
    elif appearance:
        appearance = Path(appearance)
        from .concept_review import panels

        sections.extend(panels(appearance, root, gallery, url))
    sections.append(
        '<h2 id="performance">Living performance</h2><p>7.5 seconds at 50 fps. Idle and asymmetric blink, suspicion, half-smirk, speech, recoil and recovery.</p><div class="row">'
        + "".join(
            video(root / (key + ".mp4"), label)
            for key, label in [("front", "Front"), ("three-quarter", "Three-quarter")]
        )
        + '</div><button id="play">Play both from start</button><button id="pause">Pause both</button><details><summary>Quarter-speed playback</summary>'
        + video(
            root / "quarter-speed.mp4",
            "Blink, suspicion, half-smirk, speech and recoil",
        )
        + "</details>"
    )
    if "blink-macro" in movies:
        sections.append(
            "<h3>Acting blink at native eye resolution</h3>"
            + video(
                root / "blink-macro.mp4", "Performance frames 43–63 at quarter speed"
            )
        )
    sections.append(
        '<h2 id="parity">Neutral likeness</h2><p>Each row uses the same orthographic camera, lighting and color management. Select any image to see its original pixels.</p>'
    )
    portraits = root / "portraits"
    diff = root / "differences"
    diff.mkdir(exist_ok=True)
    metrics = {}
    for cam in ("front", "three-quarter", "left-profile", "eye-front", "eye-profile"):
        src = portraits / "source/neutral" / (cam + ".png")
        fit = portraits / "B/neutral" / (cam + ".png")
        dst = diff / (cam + ".png")
        metrics[cam] = compare(src, fit, dst)
        sections.append(
            gallery(
                cam.replace("-", " ").title(),
                [
                    (src, "Untouched 4K cage"),
                    (fit, "Canonical MetaHuman"),
                    (dst, "Per-pixel difference"),
                ],
            )
        )
    (root / "neutral-differences.json").write_text(json.dumps(metrics, indent=2))
    sections.append('<h2 id="macros">Facial hair and eyelid motion</h2>')
    for cam in ("eye-front", "eye-profile"):
        sections.append(
            gallery(
                cam.replace("-", " ").title(),
                [
                    (portraits / "B" / phase / (cam + ".png"), label)
                    for phase, label in [
                        ("neutral", "Neutral"),
                        ("32", "Half-blink"),
                        ("40", "Closed"),
                    ]
                ],
            )
        )
    sections.append(
        gallery(
            "Beard at three-quarter",
            [
                (portraits / "B" / p / "beard.png", p.title())
                for p in ("speech", "wince")
            ],
        )
    )
    sections.append(
        "<details><summary>Inspect the contribution of the 3D stubble</summary>"
    )
    for phase in ("speech", "wince"):
        sections.append(
            gallery(
                phase.title(),
                [
                    (
                        portraits / "without-fibers" / phase / "beard.png",
                        "Material only",
                    ),
                    (
                        portraits / "B" / phase / "beard.png",
                        "Material and bound fibers",
                    ),
                ],
            )
        )
    sections.append("</details>")
    sections.append(
        '<h2 id="data">Source-to-skin distance</h2><p>Area-weighted 95th percentile in millimeters. All three heads use identical observed cage triangles, anatomical assignments, and physical scale. Protected moving seams are included in these whole-region values.</p><table><tr><th>Region</th><th>Samples</th><th>Pilot 1</th><th>Showcase</th><th>Canonical</th></tr>'
    )
    table = read("lookdev/region-comparison.json")
    for k, row in table["Canonical"].items():
        sections.append(
            f"<tr><th>{html.escape(k)}</th><td>{row['samples']:,}</td>"
            + "".join(
                f"<td>{table[h][k]['p95_mm']:.3f}</td>"
                for h in ("Pilot 1", "Showcase", "Canonical")
            )
            + "</tr>"
        )
    sections.append("</table><h3>Raw DNA and material evidence</h3>")
    rest = optics["neutral"]
    ap = optics["iris_coverage"]
    sections.append(
        f"<p>Neutral pupil yaw {rest['eyeLeft'][0]:.3f}° / {rest['eyeRight'][0]:.3f}°. Central iris coverage {100 * ap['L']:.2f}% / {100 * ap['R']:.2f}%. Closed orbital self-contact pairs {contacts['orbital_self_pairs']}. Anterior globe pairs {contacts['eyeLeft']['anterior_triangle_pairs']} / {contacts['eyeRight']['anterior_triangle_pairs']}.</p>"
    )
    coverage = rig["coverage"]
    sections.append(
        "<p>"
        + ", ".join(
            f"{row['responded_to_probes']}/{row['lod0_count']} {html.escape(k)}"
            for k, row in coverage.items()
        )
        + f". A separate process without Blender reproduced all four raw output arrays across {replay['frames']} frames. The DNA carries LOD0 geometry, neutral joints and facial correctives. Primary head and neck animation, bound groom and material textures are companion assets.</p>"
    )
    sections.append(
        f"<p>{groom['brow_fibers']:,} brow fibers and {groom['beard_fibers']:,} beard and stubble fibers use triangle attachments. Albedo, tangent normals and roughness use 4096² head UV maps. The 1.5 mm cavity bake samples the original scan geometry. WM1–3 and CM1–3 use the exported MetaHuman expression masks.</p>"
    )
    lash = read("lash-contacts.json")
    sections.append(
        f"<p>Central contacting lash-card pairs changed from {lash['Showcase']['central_root_card_pairs']} to {lash['Canonical']['central_root_card_pairs']} at full closure. Intersecting triangle pairs changed from {lash['Showcase']['central_root_triangle_pairs']} to {lash['Canonical']['central_root_triangle_pairs']}.</p>"
    )
    if (root / "lookdev/curves.json").is_file():
        sections.append("<h3>Half-blink upper-lid error</h3><ul>")
        for clip, rows in read("lookdev/curves.json").items():
            for row in rows:
                if row["target_phase"] == 0.5:
                    sections.append(
                        f"<li>{html.escape(clip)} · {row['mae_px']:.2f} px mean absolute error over {row['columns']} image columns</li>"
                    )
        sections.append("</ul>")
    findings = read("inspection.json")
    sections.append(
        "<h3>Visual inspection</h3><ul>"
        + "".join("<li>" + html.escape(s) + "</li>" for s in findings["observations"])
        + "</ul>"
    )
    links = [
        (dna, "Canonical head DNA"),
        ((appearance or root) / "groom.npz", "Bound strand geometry"),
        (
            root / "performance.npz",
            "Rendered controls, wrinkle weights and neck quaternions",
        ),
        (root / "performance.json", "Expression coverage in the reel"),
        (root / "rig-verification/evaluation.json", "LOD0 coverage"),
        (root / "native-optics.json", "Straight gaze and lid aperture"),
        (root / "native-replay.json", "Standalone native replay"),
        (root / "movies.json", "Decoded video and audio checks"),
        (root / "lookdev/pbr.json", "Cage material provenance"),
        (root / "poses/poses.json", "Pose and intersection counts"),
        (root / "lookdev/region-comparison.json", "Region distances"),
        (root / "neutral-differences.json", "Image differences"),
    ]
    links.extend(
        [
            (root / "cage-source.json", "Cage identity and topology"),
            (root / "lash-contacts.json", "Lash-card contact counts"),
        ]
    )
    if (root / "lookdev/curves.json").is_file():
        links.append((root / "lookdev/curves.json", "All measured blink phases"))
    for key in (
        "albedo",
        "normal",
        "roughness",
        "cavity",
        "scan-hair",
        "skin-hair-mask",
    ):
        path = (appearance if appearance and key == "albedo" else root / "lookdev") / (
            key + ".png"
        )
        links.append((path, key.replace("-", " ").title()))
    sections.append(
        '<p class="links">'
        + "".join(f'<a href="{url(p)}">{s}</a>' for p, s in links)
        + "</p>"
    )
    css = ":root{color-scheme:dark}body{background:#1c1c1b;color:#f1ede6;font:16px/1.55 system-ui,sans-serif;margin:auto;max-width:1250px;padding:3vw}h1{font:4.4rem Georgia;margin:0}h2{margin-top:2.5rem}nav,.links{display:flex;flex-wrap:wrap;gap:1rem}a,summary{color:#e7bd8e}.row{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0;flex:1 1 220px}img,video{width:100%;height:auto}figcaption{color:#d0c4b9}table{border-collapse:collapse}td,th{padding:.45em .9em;border-bottom:1px solid #555;text-align:left}button,summary{margin:10px 8px 5px 0;cursor:pointer}details{max-width:750px}p{max-width:92ch}"
    js = "const [a,b]=document.querySelectorAll('video');document.getElementById('play').onclick=()=>{a.currentTime=b.currentTime=0;b.muted=true;a.play();b.play()};document.getElementById('pause').onclick=()=>{a.pause();b.pause()}"
    pending_page = page.with_suffix(".pending.html")
    pending_page.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'
        + name
        + " · canonical review</title><style>"
        + css
        + "</style><main>"
        + "".join(sections)
        + "</main><script>"
        + js
        + "</script></html>",
        encoding="utf8",
    )
    pending_page.replace(page)
    return str(page)

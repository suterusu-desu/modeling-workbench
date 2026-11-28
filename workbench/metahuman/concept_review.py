"""Matched photographic, material-only and groomed evidence for a concept-driven skin pass."""

import html
import json

from ..portrait_parity import compare


def panels(appearance, root, gallery, url):
    current = appearance / "current/skin-check"
    before = appearance / "previous"
    receipt = json.loads((appearance / "continuity.json").read_text())
    config = json.loads((appearance / "case.json").read_text())
    baseline = config.get("baseline_label", "Previous canonical")
    sections = ["<h2>Concept and rendered skin</h2>"]
    for view, camera in (("front", "front"), ("left", "left-profile")):
        name = camera + ".png"
        sections.append(
            gallery(
                view.title(),
                [
                    (appearance / "references" / (view + ".png"), "Original concept"),
                    (before / "portraits/B/neutral" / name, baseline),
                    (root / "portraits/B/neutral" / name, "Concept-locked canonical"),
                ],
            )
        )
    sections.append(
        "<p>The concept uses its original photographic lighting. The two rendered columns share the same camera, shader lighting, and color management. Select images for native pixels.</p>"
    )
    sections.append("<h3>Pigment continuity</h3>")
    projection = json.loads((appearance / "projection.json").read_text())
    share = 100 * projection["covered_texels"] / projection["surface_texels"]
    sections.append(
        f"<p>{len(projection['views'])} registered captures supplied most of the pigment on {share:.1f}% of the head UV texels. The other texels use a feathered transition to the prior albedo or protected native material. The skin keeps the 4K pore normal, roughness and cavity layers and the animated WM and CM responses.</p>"
    )
    counts = receipt["introduced_material_steps"]
    marked = sum(v["coherent_steps"] for v in counts.values())
    samples = sum(v["sample_pixels"] for v in counts.values())
    sections.append(
        f"<p>{marked} introduced color steps across {samples:,} tested pixels in {len(counts)} skin regions. The test compares local luminance and chroma changes against the most face-on visible pigment reference. Creases and jaw-to-neck depth edges are reported separately in the shaded images.</p>"
    )
    palette = receipt["matched_skin_median_sRGB"]
    sections.append(
        "<table><tr><th>Matched skin patches</th><th>Median sRGB</th></tr>"
        + "".join(
            f"<tr><th>{title}</th><td>{', '.join(f'{v:.1f}' for v in palette[key])}</td></tr>"
            for key, title in [
                ("concept", "Concept"),
                ("previous", html.escape(baseline)),
                ("current", "Current"),
            ]
        )
        + "</table>"
    )
    sections.append(
        gallery(
            "Shaved skin under identical lighting",
            [
                (before / "skin-check/shaved/front.png", "Previous material"),
                (current / "shaved/front.png", "Concept pigment"),
                (
                    appearance / "material-seams.png",
                    "Tested pigment · flagged steps in pink",
                ),
            ],
        )
    )
    sections.append("<details><summary>Facial hair at native resolution</summary>")
    for name in (
        "beard-front",
        "beard-three-quarter",
        "brow-front",
        "brow-three-quarter",
    ):
        file = name + ".png"
        sections.append(
            gallery(
                name.replace("-", " ").title(),
                [
                    (before / "skin-check/groomed" / file, baseline),
                    (current / "shaved" / file, "Shaved"),
                    (current / "groomed" / file, "Bound strands"),
                ],
            )
        )
    for pose in ("speech", "wince"):
        sections.append(
            gallery(
                pose.title() + " · beard",
                [
                    (before / "portraits/B" / pose / "beard.png", baseline),
                    (root / "portraits/without-fibers" / pose / "beard.png", "Shaved"),
                    (root / "portraits/B" / pose / "beard.png", "Bound strands"),
                ],
            )
        )
        sections.append(
            gallery(
                pose.title() + " · brow",
                [
                    (before / "skin-check" / pose / "brow.png", baseline),
                    (current / pose / "brow.png", "Concept-locked canonical"),
                ],
            )
        )
    sections.append("</details>")
    delta = appearance / "differences"
    delta.mkdir(exist_ok=True)
    entries = {}
    for cam in ("front", "three-quarter", "left-profile"):
        file = cam + ".png"
        entries[cam] = compare(
            before / "portraits/B/neutral" / file,
            root / "portraits/B/neutral" / file,
            delta / file,
        )
    (delta / "metrics.json").write_text(json.dumps(entries, indent=2))
    sections.append(
        "<details><summary>Material change at fixed geometry</summary>"
        + gallery(
            "Previous to current", [(delta / (key + ".png"), key) for key in entries]
        )
        + "</details>"
    )
    files = [
        ("continuity.json", "Continuity and skin samples"),
        ("projection.json", "Visible UV coverage"),
        ("generation-requests.json", "Generation prompts and inputs"),
        ("groom.json", "Strand counts"),
        ("strand-verification.json", "Posed follicle and length checks"),
        ("native-replay.json", "Independent replay of the new reels"),
        ("albedo.png", "4K concept albedo"),
        ("coverage.png", "UV coverage map"),
        ("differences/metrics.json", "Material image differences"),
    ]
    for view in projection["views"]:
        files.append((view + "/camera-locked.png", "Registered " + view + " pigment"))
        files.append((view + "/registration.json", view + " silhouette alignment"))
    if (appearance / "generation.json").is_file():
        files.append(("generation.json", "Saved generation receipt"))
    sections.append(
        '<p class="links">'
        + "".join(
            f'<a href="{url(appearance / path)}">{label}</a>' for path, label in files
        )
        + "</p>"
    )
    return sections

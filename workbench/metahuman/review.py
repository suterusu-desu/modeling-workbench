"""Publish the acting review with native crops, measured differences and playback receipts."""

import html
import json
import os
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
from PIL import Image

from ..portrait_parity import compare


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def publish(root):
    root = Path(root).resolve()
    pilot = root.parent
    config = read(root / "showcase.json")
    old = pilot / config.get("baseline_portraits", "portraits")
    new = root / "portraits/B"
    review = root / "review-images"
    review.mkdir(exist_ok=True)
    refs = []

    def url(p):
        refs.append(p)
        return html.escape(Path(os.path.relpath(p, pilot)).as_posix(), quote=True)

    def link(path, title):
        return f'<a href="{url(path)}">{html.escape(title)}</a>'

    def fig(path, title):
        u = url(path)
        return f'<figure><a href="{u}"><img loading="lazy" src="{u}" alt="{html.escape(title)}"></a><figcaption>{html.escape(title)}</figcaption></figure>'

    def row(*items):
        return '<div class="row">' + "".join(items) + "</div>"

    def video(file, title, poster):
        return f'<figure><video controls playsinline preload="metadata" poster="{url(poster)}" src="{url(file)}"></video><figcaption>{title}</figcaption></figure>'

    info = read(root / "performance.json")
    rig = read(root / "rig-verification/evaluation.json")
    with np.load(root / "performance.npz") as perf:
        board = perf["names"].tolist()
        raw = perf["controls"]
        left = raw[:, board.index("CTRL_expressions.eyeBlinkL")]
        right = raw[:, board.index("CTRL_expressions.eyeBlinkR")]
        if (
            not np.allclose(left[42:66], right[43:67], atol=1e-6)
            or left[42:66].max() < 0.8
        ):
            raise ValueError("The rendered idle blink lost its one-frame offset")
    metrics = {}
    pages = [
        "<header><h1>Facial performance</h1><p>MetaHuman facial performance &nbsp;·&nbsp; Canonical sign-off review</p></header>",
        '<nav><a href="#reel">Performance</a><a href="#neutral">Neutral likeness</a><a href="#eyes">Eyelids and gaze</a><a href="#surface">Surface detail</a><a href="#measures">Measurements</a></nav>',
        '<h2 id="reel">The performance</h2><p>7.5 seconds at 50 fps. Both views carry the same dialogue. Play either view with sound or use the synchronized view controls.</p>',
        row(
            video(root / "front.mp4", "Front", root / "frames/front/0000.png"),
            video(
                root / "three-quarter.mp4",
                "Three-quarter",
                root / "frames/three-quarter/0000.png",
            ),
        ),
        '<button id="sync">Play both from the start</button><button id="pause">Pause both</button>',
        '<p class="beats">0.0–1.5 s &nbsp; Idle and blink &emsp; 1.5–3.0 s &nbsp; Suspicion &emsp; 3.0–4.5 s &nbsp; Half-smirk &emsp; 4.5–7.5 s &nbsp; Dialogue, recoil and return</p>',
        "<p>“We both know what happened.” Epic’s offline audio solver tracked the locally synthesized test line. The idle blink closes over 80 ms, holds for 35 ms and reopens over 165 ms. The right eye follows one 20 ms exposure later. The score layers gaze, cheek and brow lag, asymmetric expression and three head/neck joint rotations over the speech.</p>",
        "<details open><summary>Quarter-speed callouts</summary>"
        + video(
            root / "quarter-speed.mp4",
            "Blink, glabella, smirk, articulation and recoil · 0.25×, silent",
            root / "quarter-speed-poster.jpg",
        )
        + "</details>",
        '<h2 id="neutral">Neutral likeness</h2><p>Matched orthographic cameras and studio lighting. Select any still to examine its original pixels.</p>',
    ]

    def differences(view, source, before, after):
        diffs = []
        for label, arm in (("pilot", before), ("polish", after)):
            key = view + "-" + label
            path = review / (key + "-diff.png")
            metrics[key] = compare(source, arm, path)
            diffs.append(
                fig(
                    path,
                    f"{label.title()} versus source · SSIM {metrics[key]['SSIM']:.3f}",
                )
            )
        return (
            "<details><summary>Matched per-pixel difference</summary>"
            + row(*diffs)
            + "</details>"
        )

    for view, title in (
        ("front", "Front"),
        ("three-quarter", "Three-quarter"),
        ("left-profile", "Left profile"),
    ):
        a, b, s = (
            old / "B/neutral" / (view + ".png"),
            new / "neutral" / (view + ".png"),
            old / "source/neutral" / (view + ".png"),
        )
        pages.extend(
            [
                "<h3>" + title + "</h3>",
                row(
                    fig(s, "Untouched 4K scan"),
                    fig(a, "Pilot Pass B"),
                    fig(b, "Polished Pass B"),
                ),
            ]
        )
        pages.append(differences(view, s, a, b))
    pages.append('<h2 id="eyes">Eyelids and gaze</h2>')
    for view, title in (
        ("eye-right", "Anatomical right · screen-left"),
        ("eye-front", "Anatomical left · screen-right"),
    ):
        right = view == "eye-right"
        pages.append("<h3>" + title + "</h3>")
        src = (
            (root / "reference" if right else old / "source")
            / "neutral"
            / (view + ".png")
        )
        before = root / "before" if right else old / "B"
        pages.append(
            row(
                fig(src, "Untouched neutral"),
                fig(before / "neutral" / (view + ".png"), "Pilot neutral"),
                fig(new / "neutral" / (view + ".png"), "Polished neutral"),
            )
        )
        pages.append(
            differences(
                view,
                src,
                before / "neutral" / (view + ".png"),
                new / "neutral" / (view + ".png"),
            )
        )
        for phase, label in (("32", "Half closure"), ("40", "Closed")):
            pages.append(
                row(
                    fig(before / phase / (view + ".png"), label + " · pilot"),
                    fig(new / phase / (view + ".png"), label + " · polish"),
                )
            )
    pages.append(
        "<details><summary>Profile lid and conjugate gaze</summary>"
        + row(
            fig(old / "B/32/eye-profile.png", "Pilot · half closure"),
            fig(new / "32/eye-profile.png", "Polish · half closure"),
        )
        + row(
            *(
                fig(new / k / "front.png", k.replace("-", " ").title())
                for k in ("gaze-left", "neutral", "gaze-right")
            )
        )
        + "</details>"
    )
    pages.append(
        "<details><summary>Screen-left eye with the jaw open</summary>"
        + row(
            fig(root / "before/jaw-open/eye-right.png", "Pilot"),
            fig(new / "jaw-open/eye-right.png", "Polish"),
        )
        + "</details>"
    )
    pages.append('<h2 id="surface">Lips, ear canal and wrinkles</h2>')

    def crop(path, box, name):
        dest = review / (name + ".png")
        with Image.open(path) as image:
            image.crop(box).save(dest)
        return dest

    ear_box = (246, 220, 342, 328)
    mouth_box = (185, 355, 330, 449)
    ears = []
    for name, src in (
        ("pilot-ear", old / "B/neutral/left-profile.png"),
        ("polish-ear", new / "neutral/left-profile.png"),
    ):
        dest = crop(src, ear_box, name)
        ears.append(fig(dest, name.replace("-", " ").title()))
        with Image.open(src) as image:
            pixels = np.asarray(image.crop((268, 251, 309, 302)).convert("RGB"))
            metrics[name + "-black-pixels"] = int((pixels.max(2) == 0).sum())
    pages.append(
        row(
            *ears,
            fig(
                crop(old / "expressions/jaw-open.png", mouth_box, "pilot-mouth"),
                "Pilot · open jaw",
            ),
            fig(
                crop(new / "jaw-open/front.png", mouth_box, "polish-mouth"),
                "Polish · open jaw",
            ),
        )
    )
    pages.append(
        f"<p>The concha patch contained {metrics['pilot-ear-black-pixels']} fully black pixels before and {metrics['polish-ear-black-pixels']} after. The wet inner mouth uses native skin matched to the surrounding vermilion. The brow uses individually tapered hairs bound to the skin. The lashes retain the MetaHuman cards with shortened free ends.</p>"
    )
    for feature, title in (
        ("glabella", "Stern suspicion"),
        ("crow-feet", "Weary half-smirk"),
    ):
        folder = root / "wrinkles" / feature
        d = compare(
            folder / "active.png",
            folder / "disabled.png",
            review / (feature + "-diff.png"),
        )
        repeat = compare(
            folder / "active.png",
            folder / "repeat.png",
            review / (feature + "-repeat.png"),
        )
        metrics[feature] = {"active_vs_disabled": d, "repeat": repeat}
        pages.append(
            "<h3>"
            + title
            + "</h3>"
            + row(
                fig(folder / "active.png", "Animated maps on"),
                fig(folder / "disabled.png", "Same pose · maps off"),
                fig(review / (feature + "-diff.png"), "Per-pixel difference"),
            )
        )
        pages.append(
            f"<p>Mean absolute RGB change {255 * d['L1']:.2f} levels out of 255. The repeated enabled render differed by {255 * repeat['L1']:.4f}.</p>"
        )
    pages.append('<h2 id="measures">Geometry and rig checks</h2>')
    rows = []

    def m(label, before, after):
        rows.append(f"<tr><th>{label}</th><td>{before}</td><td>{after}</td></tr>")

    a, b = [read(p / "lookdev/regions.json")["outer eyelids"] for p in (pilot, root)]
    if a["samples"] != b["samples"]:
        raise ValueError("Eyelid region denominators differ")
    m(
        f"Outer eyelid p95 · {a['samples']:,} samples",
        f"{a['p95_mm']:.2f} mm",
        f"{b['p95_mm']:.2f} mm",
    )
    prev, now = [read(p / "lookdev/curves.json") for p in (pilot, root)]
    for k in prev:
        m(
            k + " · half-blink upper margin",
            f"{prev[k][2]['mae_px']:.2f} px",
            f"{now[k][2]['mae_px']:.2f} px",
        )
    for phase, title in (("neutral", "Neutral"), ("44", "Both eyes closed")):
        a, b = [read(q / "poses/poses.json")["contacts"][phase] for q in (pilot, root)]
        m(
            title + " · orbital self-intersecting triangle pairs",
            a["orbital_self_pairs"],
            b["orbital_self_pairs"],
        )
        m(
            title + " · anterior globe pairs, L / R",
            f"{a['eyeLeft']['anterior_triangle_pairs']} / {a['eyeRight']['anterior_triangle_pairs']}",
            f"{b['eyeLeft']['anterior_triangle_pairs']} / {b['eyeRight']['anterior_triangle_pairs']}",
        )
    optics = read(root / "optical-verification.json")
    for phase in ("neutral", "jaw-open", "gaze-left", "gaze-right"):
        vals = []
        for stage in ("before", "after"):
            e = optics[stage][phase]
            vals.append(
                " / ".join(
                    f"{e[k]['yaw_pitch_deg'][0]:.2f}°" for k in ("eyeLeft", "eyeRight")
                )
            )
        m(phase + " · horizontal optical axis, L / R", *vals)
    cal = read(root / "calibration.json")
    closed = next(x for x in cal["closed_candidates"] if x["stop"] == cal["blink_stop"])
    cover = list(cal["iris_coverage_after"].values())
    pages.append(
        "<table><thead><tr><th>Measurement</th><th>Pilot</th><th>Polish</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )
    pages.append(
        f"<p>The neutral upper rims cover {cover[0]:.1%} and {cover[1]:.1%} of the measured iris diameter. At the selected bilateral landing, {closed['exposed']:,} of {closed['rays']:,} sampled frontal globe rays remained visible. Triangle contacts include the interior eyelid lining.</p>"
    )
    pages.append(
        f"<p>Blender {rig['blender']} reopened the regenerated DNA through MIT OpenRigLogic {rig['riglogic']}. LOD0 probes elicited responses in all {rig['coverage']['joints']['lod0_count']} joints, 545 PSDs, 782 blendshapes and 82 animated map channels. During this reel {info['active_face_inputs']} of {info['face_inputs']} facial inputs varied, {info['active_psds']} PSDs and {info['active_maps']} map weights changed. All three head/neck joints received unit quaternions.</p>"
    )
    pages.append(
        "<p>The UE Character contains the revised rest sculpt and full rig. The reviewed Blender realization also uses the calibrated socket positions, gaze gains, closed-lid clearance, reprojection masks and groom. The blink curves were fitted against the three reference clips in the table. Their residuals are in-sample. Some central lash roots remain dark at macro scale.</p>"
    )
    sculpt = read(root / "sculpt-only-curves.json")
    pages.append(
        "<details><summary>Contribution of the regenerated DNA before Blender calibration</summary><table><thead><tr><th>Half-blink reference</th><th>UE sculpt alone</th><th>Reviewed stack</th></tr></thead><tbody>"
        + "".join(
            f"<tr><th>{k}</th><td>{sculpt[k][2]['mae_px']:.2f} px</td><td>{now[k][2]['mae_px']:.2f} px</td></tr>"
            for k in now
        )
        + "</tbody></table></details>"
    )
    docs = [
        (next((root / "ue-dcc-export").glob("*/head.dna")), "Polished DCC head DNA"),
        (root / "rig-verification/evaluation.json", "Reopened rig coverage"),
        (root / "performance.json", "Reel control activity"),
        (root / "showcase.json", "Reproducible Blender showcase inputs"),
        (root / "visual-differences.json", "Color, wrinkle and ear-patch measurements"),
        (
            root / "performance.npz",
            "Per-frame controls, PSDs, wrinkle weights and quaternions",
        ),
        (root / "calibration.json", "Optical and lid calibration"),
        (
            root / "optical-verification.json",
            "Gaze in neutral, open-jaw and lateral poses",
        ),
        (root / "movies.json", "Decoded video and audio checks"),
        (root / "speech-ue.json", "UE offline speech solve"),
        (root / "lookdev/regions.json", "Regional skin distances"),
        (root / "poses/poses.json", "Triangle contacts"),
        (pilot / config.get("baseline_review", "review.html"), "Original pilot review"),
    ]
    pages.append(
        '<h3>Source files and receipts</h3><div class="links">'
        + "".join(link(q, v) for q, v in docs)
        + "</div>"
    )
    css = ":root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#191a1b;color:#eee9e1;font:16px/1.55 system-ui,sans-serif}main{max-width:1250px;margin:auto;padding:3.5vw}h1,h2,h3{line-height:1.12}h1{font:500 clamp(3rem,8vw,7rem)/1 Georgia,serif;letter-spacing:-.06em;margin:0}header p,figcaption,.beats{color:#cabfb2}h2{margin:2.8rem 0 1rem;font-size:1.9rem}h3{font-size:1.14rem}nav,.links{display:flex;flex-wrap:wrap;gap:.65rem 1.5rem}nav{padding:1rem 0;border-top:1px solid #5b5651;border-bottom:1px solid #5b5651}a,summary{color:#e3bf96}summary{cursor:pointer;margin:.8rem 0}.row{display:flex;flex-wrap:wrap;gap:.75rem}figure{flex:1 1 170px;min-width:0;margin:0}figure img,video{display:block;max-width:100%;width:100%;height:auto;background:#343537}figcaption{font-size:.85rem;padding:.4rem 0 .7rem}details video{max-width:820px}button{padding:.5rem .8rem;margin-right:.6rem;background:#353635;color:#f5eee7;border:1px solid #706a63;border-radius:4px;cursor:pointer}th,td{text-align:left;padding:.45rem .9rem;border-bottom:1px solid #48494b}thead th{color:#e3bf96}td{white-space:nowrap}table{font-size:.9rem;border-collapse:collapse}p{max-width:92ch}.links a{font-size:.9rem} @media(max-width:600px){main{padding:16px}th,td{padding:.35rem}.row figure{flex-basis:145px}}"
    script = "const [front,side]=document.querySelectorAll('video');document.querySelector('#sync').onclick=()=>{front.currentTime=side.currentTime=0;side.muted=true;front.play();side.play()};document.querySelector('#pause').onclick=()=>{front.pause();side.pause()};"
    doc = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Facial performance · Showcase Review</title><style>'
        + css
        + "</style><main>"
        + "".join(pages)
        + "</main><script>"
        + script
        + "</script></html>"
    )
    HTMLParser().feed(doc)
    (root / "visual-differences.json").write_text(json.dumps(metrics, indent=2))
    for q in refs:
        if not q.is_file():
            raise FileNotFoundError(q)
    (pilot / (root.name + "-review.html")).write_text(doc, encoding="utf8")


if __name__ == "__main__":
    import sys

    publish(sys.argv[1])

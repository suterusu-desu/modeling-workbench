"""Publish matched source, DNA appearance, and phase-aligned blink evidence."""

import html
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .dna_runtime import controls
from .video_motion import decode

VIEWS = ("front", "three-quarter", "left-profile")
MACROS = ("eye-front", "eye-profile")
CLIPS = ("ref-blink-kling4", "ref-blink-natural-kling4", "ref-blink-left-kling4")


def rgb(path):
    with Image.open(path) as source:
        rgba = source.convert("RGBA")
    out = Image.new("RGB", rgba.size, (59, 60, 62))
    out.paste(rgba, mask=rgba.getchannel("A"))
    return out


def replay(path, track):
    from scipy.ndimage import median_filter

    data = np.load(track / "motion.npz")
    peak = int(data["indices"][-1])
    curve = median_filter(data["closure"], 3)
    opening = np.minimum.accumulate(curve[peak:])
    closing = np.maximum.accumulate(curve[: peak + 1])
    ids = []
    for f in range(105):
        amount = controls(f)["CTRL_expressions.eyeBlinkL"]
        index = (
            int(np.argmin(abs(closing - amount)))
            if f <= 47
            else peak + int(np.argmin(abs(opening - amount)))
        )
        ids.append(index)
    requested = set(ids)
    cache = {}
    import cv2

    for i, frame in enumerate(decode(path)):
        if i in requested:
            stabilized = cv2.warpAffine(
                frame,
                data["transforms"][i],
                (frame.shape[1], frame.shape[0]),
                borderMode=cv2.BORDER_REPLICATE,
            )
            cache[i] = Image.fromarray(stabilized)
        if len(cache) == len(requested):
            break
    return ids, cache


def write_movies(out, generator):
    out.mkdir(parents=True, exist_ok=True)
    movies = [av.open(str(out / name), "w") for name in ("normal.mp4", "slow.mp4")]
    streams = [
        movie.add_stream("libx264", rate=rate) for movie, rate in zip(movies, (200, 50))
    ]
    try:
        for f, image in enumerate(generator):
            for movie, stream in zip(movies, streams):
                if f == 0:
                    stream.width, stream.height = image.size
                    stream.options = {"crf": "16", "preset": "fast"}
                    stream.pix_fmt = "yuv420p"
                for packet in stream.encode(av.VideoFrame.from_image(image)):
                    movie.mux(packet)
        for movie, stream in zip(movies, streams):
            for packet in stream.encode():
                movie.mux(packet)
    finally:
        for movie in movies:
            movie.close()
    for name, rate in (("normal", 200), ("slow", 50)):
        with av.open(str(out / (name + ".mp4"))) as verify:
            frames = [float(f.pts * f.time_base) for f in verify.decode(video=0)]
            if len(frames) != 105 or not np.allclose(frames, np.arange(105) / rate):
                raise ValueError(f"Encoded frame or timing mismatch in {name}")


def movies(root, refs):
    root, refs = Path(root), Path(refs)
    source = root / "veteran-frames/motion"
    out = root / "veteran-motion"
    for view in VIEWS:
        write_movies(
            out / view, (rgb(source / view / f"{f:04}.png") for f in range(105))
        )
    clips = []
    for name in CLIPS:
        track = refs / name
        clips.append(
            replay(
                json.loads((track / "measurement.json").read_text())["source"], track
            )
        )
    ict = [Image.fromarray(frame) for frame in decode(refs / "normal.mp4")]

    def montage():
        size = 320
        font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 17)
        for f in range(105):
            # The ICT movie starts at blink onset, 120 ms into the DNA clip.
            j = min(max(f - 24, 0), len(ict) - 1)
            panels = [
                (rgb(source / v / f"{f:04}.png"), "MetaHuman · " + v) for v in VIEWS
            ]
            panels.append((ict[j], "ICT 06 · front"))
            for name, (lookup, cache) in zip(CLIPS, clips):
                panels.append((cache[lookup[f]], name))
            canvas = Image.new("RGB", (4 * size, 2 * (size + 30)), (34, 35, 37))
            draw = ImageDraw.Draw(canvas)
            for i, (im, label) in enumerate(panels):
                x, y = i % 4 * size, i // 4 * (size + 30)
                canvas.paste(im.resize((size, size), Image.Resampling.LANCZOS), (x, y))
                draw.text((x + 5, y + size + 3), label, font=font, fill="white")
            yield canvas

    write_movies(out / "comparison", montage())
    receipt = {
        "frames": 105,
        "evaluation_fps": 200,
        "slow_fps": 50,
        "left_onset": 24,
        "right_onset": 25,
        "phase_matched_reference_frames": {k: v[0] for k, v in zip(CLIPS, clips)},
        "ict_source": str(refs / "normal.mp4"),
    }
    (out / "movies.json").write_text(json.dumps(receipt, indent=2))


def publish(root, refs):
    from .portrait_parity import compare
    import os

    root, refs = Path(root), Path(refs)
    area = root / "veteran-frames"
    pages = []

    def figure(path, title):
        rel = Path(os.path.relpath(path, root)).as_posix()
        return f'<figure><a href="{rel}"><img src="{rel}" alt="{html.escape(title)}"></a><figcaption>{html.escape(title)}</figcaption></figure>'

    def row(items):
        pages.append("<section>" + "".join(items) + "</section>")

    def video(path):
        return f'<video controls loop muted playsinline preload="metadata" src="{path}"></video>'

    metrics = {}
    for view in (*VIEWS, *MACROS):
        path = lambda look: area / look / "neutral" / (view + ".png")
        diff = area / ("diff-" + view + ".png")
        metrics[view] = compare(path("source"), path("B"), diff)
        pages.append(f"<h3>{view.replace('-', ' ').title()}</h3>")
        row(
            [
                figure(path("source"), "Untouched 4K bare-head GLB"),
                figure(path("B"), "Pass B · Veteran reprojection"),
                figure(diff, "Per-pixel RGB difference"),
            ]
        )
        pages.append(
            "<details><summary>Native MetaHuman look</summary>"
            + figure(path("A"), "Pass A · exported skin and eye textures")
            + "</details>"
        )
    (area / "neutral-parity.json").write_text(json.dumps(metrics, indent=2))
    regions = json.loads((root / "lookdev/regions.json").read_text())
    pages.append(
        "<h2>Neutral surface distance</h2><p>Area-weighted distance from observed source skin to the final rigidly registered MetaHuman head, in millimeters.</p><table><tr><th>Region</th><th>Samples</th><th>Median</th><th>p95</th></tr>"
    )
    pages.extend(
        f"<tr><td>{k}</td><td>{v['samples']:,}</td><td>{v['p50_mm']:.2f}</td><td>{v['p95_mm']:.2f}</td></tr>"
        for k, v in regions.items()
    )
    pages.append(
        "</table><h2>Living blink</h2><p>80 ms close, 35 ms hold, 165 ms reopen. Right eye starts 5 ms later. Each reference clip is sampled by measured aperture during closing and reopening.</p>"
    )
    for name in ("comparison", *VIEWS):
        pages.append(
            "<h3>"
            + name.title()
            + "</h3><section>"
            + "".join(
                f"<figure>{video('veteran-motion/' + name + '/' + rate + '.mp4')}<figcaption>{caption}</figcaption></figure>"
                for rate, caption in (
                    ("normal", "Real time"),
                    ("slow", "Quarter speed"),
                )
            )
            + "</section>"
        )
    for view in MACROS:
        pages.append("<h3>" + view.title() + " · native eye crops</h3>")
        row(
            [
                figure(area / "B" / phase / (view + ".png"), caption)
                for phase, caption in (
                    ("neutral", "Neutral"),
                    ("32", "Left eye at 50%"),
                    ("40", "Left eye at 100%"),
                )
            ]
        )
        pages.append(
            "<details><summary>Compare Pass A at the same phases</summary><section>"
            + "".join(
                figure(area / "A" / phase / (view + ".png"), caption)
                for phase, caption in (
                    ("neutral", "Neutral"),
                    ("32", "Half closure"),
                    ("40", "Full closure"),
                )
            )
            + "</section></details>"
        )
    pages.append(
        "<h3>Reference eye crops</h3><p>Open each image to inspect its native pixels. The reference crops retain each clip’s original pixel density. Rows show neutral, half closure, and full closure from left to right.</p>"
    )
    for clip in CLIPS:
        track = refs / clip
        with np.load(track / "motion.npz") as data:
            x, y = data["x"], data["curves"][0]
            center = (int(round(np.median(x))), int(round(np.median(y))))
            half = int(np.ceil((np.ptp(x) + 50) / 2))
            phases = data["closure"][data["indices"]]
        pages.append("<h4>" + clip + "</h4>")
        images = []
        for index in (0, 2, 4):
            dest = area / "reference-crops" / clip / f"{index}.png"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(track / f"frame-{index}.png") as image:
                cx, cy = center
                image.crop((cx - half, cy - half, cx + half, cy + half)).save(dest)
            images.append(figure(dest, f"Measured phase {phases[index]:.0%}"))
        row(images)
    for view in MACROS:
        pages.append("<h4>ICT 06 · " + view + "</h4>")
        row(
            [
                figure(refs / "comparison" / view / f"{i:02}-ict.png", caption)
                for i, caption in ((0, "Neutral"), (16, "Half closure"), (32, "Closed"))
            ]
        )
    pages.append(
        "<h2>Upper-lid curve error</h2><p>Mean absolute vertical error in reference pixels. The material edge is sampled at the visible neutral lid/globe boundary, carried by the DNA skin, and projected with the existing Parity 06 camera calibration. Only overlapping chart columns contribute.</p><table><tr><th>Reference</th><th>Open</th><th>25%</th><th>50%</th><th>75%</th><th>Closed</th></tr>"
    )
    curves = json.loads((root / "lookdev/curves.json").read_text())
    pages.extend(
        f"<tr><td>{k}</td>"
        + "".join(f"<td>{v['mae_px']:.2f}</td>" for v in vs)
        + "</tr>"
        for k, vs in curves.items()
    )
    pages.append("</table><h2>Expressions</h2>")
    row(
        [
            figure(path, path.stem.replace("-", " "))
            for path in sorted((area / "expressions").glob("*.png"))
        ]
    )
    wrinkle = area / "wrinkles"
    response = compare(
        wrinkle / "active.png", wrinkle / "disabled.png", wrinkle / "diff.png"
    )
    control = compare(
        wrinkle / "active.png", wrinkle / "repeat.png", wrinkle / "repeat-diff.png"
    )
    (wrinkle / "check.json").write_text(
        json.dumps({"active_disabled": response, "repeat": control}, indent=2)
    )
    pages.append(
        f"<h2>Wrinkle contribution</h2><p>Mean absolute RGB difference on a 0–255 scale for the same closed-eye pose and seed. Switching off the animated color and normal layers changed the eye crop by {255 * response['L1']:.3f}. Repeating the enabled render changed it by {255 * control['L1']:.3f}.</p>"
    )
    row(
        [
            figure(wrinkle / name, caption)
            for name, caption in (
                ("active.png", "Enabled"),
                ("disabled.png", "Disabled"),
                ("diff.png", "Difference at the neutral-triplet scale"),
            )
        ]
    )
    rig = json.loads((root / "rig-verification/evaluation.json").read_text())
    poses = json.loads((root / "poses/poses.json").read_text())
    pages.append(
        "<h2>Rig and contact checks</h2><p>Blender "
        + rig["blender"]
        + " · OpenRigLogic "
        + rig["riglogic"]
        + f" · maximum neutral bind reconstruction error {rig['neutral_max_error_mm']:.6f} mm.</p><p>"
        + ", ".join(
            f"{v['responded_to_probes']}/{v['lod0_count']} {k}"
            for k, v in rig["coverage"].items()
        )
        + " responded to control probes. The 82 wrinkle channels drive 41 spatial masks for color and normal deltas.</p>"
    )
    pages.append(
        "<table><tr><th>Pose</th><th>Head self-pairs</th><th>Orbital self-pairs</th><th>L / R anterior globe pairs</th></tr>"
    )
    for k, label in (
        ("neutral", "Neutral"),
        ("32", "Left eye at 50%"),
        ("44", "Both eyes closed"),
    ):
        v = poses["contacts"][poses["poses"][k]]
        pages.append(
            f"<tr><td>{label}</td><td>{v['head_self_pairs']}</td><td>{v['orbital_self_pairs']}</td><td>{v['eyeLeft']['anterior_triangle_pairs']} / {v['eyeRight']['anterior_triangle_pairs']}</td></tr>"
        )
    pages.append(
        "</table><p>Geometric triangle overlaps include interior eyelid lining. The anterior-globe test uses the front third of each animated eyeball. A zero-intersection result was not achieved.</p>"
    )
    pages.append(
        "<h2>Texture provenance and visible limits</h2><p>The reopened Character reports nine 4096 × 4096 face sources. Epic’s DCC package supplies 2048 × 2048 face images, including three animated color and three animated normal atlases. Pass A uses those native exports. Pass B reprojects the original Veteran color and pore normal at 4096 × 4096. The upper-lid surface hidden in the neutral scan uses color-matched MetaHuman skin. Both passes evaluate the animated atlases through the exported mask assignments.</p><p>Pass B retains Veteran’s freckles and beard. At native eye-crop size the brow edge is uneven and the lashes bunch at full closure. The projected neutral and moving lid margins also diverge from the reference tracks. These remain visible review items alongside the geometric contacts.</p>"
    )
    for path, title in (
        ("ue-dcc-export/veteran_head.dna", "Veteran head DNA"),
        ("ue-dcc-export/MHC_Veteran/ExportManifest.json", "Epic DCC manifest"),
        ("ue-dcc-export/face-source-sizes.json", "Reopened UE face texture dimensions"),
        ("veteran-frames/neutral-parity.json", "Neutral RGB and SSIM differences"),
        ("veteran-frames/wrinkles/check.json", "Wrinkle control and response"),
        ("rig-verification/evaluation.json", "Runtime evaluation and isolated gaze"),
        ("poses/poses.json", "Per-pose contacts"),
        ("lookdev/registration.json", "Capture registration"),
        ("lookdev/curves.json", "Curve samples and p95"),
        ("veteran-motion/movies.json", "Timing and source-frame indices"),
        ("identity-proof/front-tracking.png", "Tracked front frame"),
    ):
        pages.append(f'<p><a href="{path}">{title}</a></p>')
    document = (
        '<!doctype html><meta charset="utf-8"><title>Veteran · MetaHuman pilot</title><style>body{background:#212225;color:#eee;font:16px system-ui;max-width:1440px;margin:auto;padding:2rem}section{display:flex;flex-wrap:wrap;gap:8px}figure{margin:0;flex:1 1 155px}img,video{width:100%;height:auto}a{color:#aed5ff}th,td{padding:5px 14px;text-align:left;border-bottom:1px solid #777}figcaption{padding:7px}details figure{max-width:512px}</style><h1>Veteran · MetaHuman pilot</h1><p><strong>Hold promotion.</strong> The full rig evaluates in Blender. Surface deviation and orbital contacts remain for joint review.</p><h2>Neutral likeness</h2>'
        + "".join(pages)
    )
    from html.parser import HTMLParser

    class AssetCheck(HTMLParser):
        def handle_starttag(self, tag, attrs):
            for name, value in attrs:
                if name in ("src", "href") and not (root / value).is_file():
                    raise FileNotFoundError(root / value)

    AssetCheck().feed(document)
    (root / "veteran-review.html").write_text(document, encoding="utf8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("movies", "publish"))
    parser.add_argument("pilot", type=Path)
    parser.add_argument("references", type=Path)
    args = parser.parse_args()
    {"movies": movies, "publish": publish}[args.stage](args.pilot, args.references)

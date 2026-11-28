"""Stage a locked character's direct cage materials and publish matched-camera evidence."""

import hashlib
import html
import json
import shutil
from pathlib import Path
from urllib.parse import quote

from PIL import Image

from ..portrait_parity import compare
from .media import dialogue


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(root, baseline, case):
    """Only share read-only geometry, pose and shader inputs between sibling cases."""
    if (
        root.resolve().parent != baseline.resolve().parent
        or root.resolve() == baseline.resolve()
    ):
        raise ValueError(
            "Direct transfer requires a separate sibling of the approved baseline"
        )
    dna_name = Path(case["dna_name"])
    if (
        dna_name.name != str(dna_name)
        or digest(baseline / dna_name) != case["approved_dna_sha256"]
    ):
        raise ValueError("The baseline DNA differs from the approved digest")
    receipt = json.loads((baseline / "native-replay.json").read_text())
    if receipt["dna_sha256"] != case["approved_dna_sha256"]:
        raise ValueError("Replay belongs to another baseline")
    for folder in ("appearance", "lookdev", "input"):
        if (root / folder).resolve() != root.resolve() / folder:
            raise ValueError("Material outputs must be private to the direct case")
    for name in (
        dna_name,
        "performance.npz",
        "performance.json",
        "native-replay.json",
        "anatomy.json",
        "speech.json",
        dialogue(baseline).name,
        "input/export.json",
        "lookdev/registration.json",
        "lookdev/source-registration.json",
        "appearance/eyeLeft.png",
        "appearance/eyeRight.png",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Direct transfer input copy would overwrite a shared file")
        shutil.copyfile(baseline / name, path)
    for name in ("poses", "ue-dcc-export", "lookdev/ue-graphs"):
        dest = root / name
        source = (baseline / name).resolve(strict=True)
        if not dest.exists():
            dest.symlink_to(source, target_is_directory=True)
        elif dest.resolve() != source:
            raise ValueError(f"Unexpected shared input {name}")
    (root / "appearance/material.json").write_text(
        json.dumps({"transfer": "direct-cage"})
    )


def review(root, case, baseline):
    name = case["review_filename"]
    if Path(name).name != name or not name.endswith(".html"):
        raise ValueError("Expected a local HTML review filename")
    page = root.parent / name

    def read(file):
        return json.loads(file.read_text(encoding="utf-8-sig"))

    replay = read(root / "appearance/native-replay.json")
    if replay != read(baseline / "native-replay.json") or replay["blender_loaded"]:
        raise ValueError("Independent replay differs from the locked baseline")
    pbr = read(root / "lookdev/pbr.json")
    if pbr.get("transfer") != "direct-cage" or set(pbr["maps"]) != {
        "albedo",
        "roughness",
        "normal",
    }:
        raise ValueError("Expected the direct cage maps")
    movies = read(root / "movies.json")
    for stem, fps in (("front", 50), ("three-quarter", 50), ("quarter-speed", 12.5)):
        m = movies[stem]
        if (m["frames"], m["fps"], m["audio"]) != (replay["frames"], fps, True):
            raise ValueError("Incomplete synchronized reel")
    donor = Path(read(root / "lookdev/source-registration.json")["path"])
    donor_hash = digest(donor)
    if donor_hash != read(baseline / "cage-source.json")["sha256"]:
        raise ValueError("The registered donor differs from the baseline cage")
    files = {k: root / "lookdev" / (k + ".png") for k in pbr["maps"]}
    for path in files.values():
        with Image.open(path) as image:
            if image.size != (4096, 4096):
                raise ValueError("Expected 4096-square UV maps")

    def url(path):
        if not path.is_file():
            raise FileNotFoundError(path)
        return quote(path.relative_to(page.parent).as_posix(), safe="/")

    def figure(path, caption):
        u = url(path)
        return f'<figure><a href="{u}"><img src="{u}" loading="lazy" alt="{caption}"></a><figcaption>{caption}</figcaption></figure>'

    def link(path, label):
        return f'<a href="{url(path)}">{html.escape(label)}</a>'

    subject = html.escape(case["character"])
    content = [
        f"<h1>{subject} · Direct 4K</h1>",
        "<p>Visual sign-off pending. Both heads use the same orthographic camera, lighting and AgX display transform. Open any image at native resolution.</p>",
    ]
    target = root / "portraits/B"
    differences = root / "differences"
    differences.mkdir(exist_ok=True)
    metrics = {}
    for camera in (
        "front",
        "three-quarter",
        "left-profile",
        "eye-front",
        "eye-profile",
        "eye-right",
    ):
        filename = camera + ".png"
        cage = root / "portraits/source/neutral" / filename
        current = target / "neutral" / filename
        previous = baseline / "portraits/B/neutral" / filename
        repeat = baseline / "portraits/source/neutral" / filename
        delta = differences / filename
        values = compare(cage, current, delta)
        prior = compare(cage, previous, differences / ("baseline-" + filename))
        control = compare(cage, repeat, differences / ("repeat-" + filename))
        metrics[camera] = {"direct": values, "baseline": prior, "cage_repeat": control}
        content.extend(
            [
                f"<h2>{camera.replace('-', ' ').title()}</h2><div>",
                figure(cage, "Untouched 4K cage"),
                figure(current, "Canonical MetaHuman · Direct 4K"),
                figure(delta, "Absolute RGB difference"),
                "</div>",
                f"<p>Foreground mean absolute RGB error on the 0–255 scale · Direct {255 * values['L1']:.2f} · "
                f"previous {255 * prior['L1']:.2f} · repeated cage {255 * control['L1']:.2f}. "
                + link(previous, "Previous canonical render")
                + "</p>",
            ]
        )
    # The contrast edge can move with limbus reflections even on byte-identical DNA.
    from .identity_review import margins, rgb

    aperture = {}
    for camera, recipe in (
        case.get("identity_measurements", {}).get("margins", {}).items()
    ):
        heights = {}
        for label, portrait, band in (
            ("cage", root / "portraits/source/neutral", "cage"),
            ("baseline", baseline / "portraits/B/neutral", "current"),
            ("direct", target / "neutral", "current"),
        ):
            top, bottom = margins(
                rgb(portrait / (camera + ".png")),
                recipe["x"],
                recipe["bands"].get(band, recipe["bands"]["default"]),
                camera == "eye-profile",
            )
            heights[label] = bottom - top
        aperture[camera] = heights
    if aperture:
        content.append(
            "<h2>Rendered lid opening</h2><p>Absolute aperture-height error against the cage at the calibrated 512-pixel eye cameras.</p><table><tr><th>Camera</th><th>Previous (px)</th><th>Direct (px)</th></tr>"
        )
        for camera, heights in aperture.items():
            content.append(
                f"<tr><td>{html.escape(camera)}</td><td>{abs(heights['baseline'] - heights['cage']):.2f}</td><td>{abs(heights['direct'] - heights['cage']):.2f}</td></tr>"
            )
        content.append("</table>")
    inspection = read(root / "inspection.json")
    content.extend(
        [
            "<h2>Visual inspection</h2>",
            "<p>" + html.escape(inspection["observations"]) + "</p>",
        ]
    )
    content.append("<h2>Native-resolution detail</h2><div>")
    for file, caption in (
        ("neutral/brow-front", "Brow"),
        ("neutral/beard-three-quarter", "Jaw and mustache"),
        ("32/eye-front", "Partial closure"),
        ("40/eye-front", "Closed"),
        ("speech/beard", "Speech"),
        ("wince/brow", "Wince · brow"),
        ("wince/beard", "Wince · mouth"),
    ):
        content.append(figure(target / (file + ".png"), caption))
    content.append("</div><h2>Performance</h2>")
    for stem, caption in (
        ("front", "Front · 7.5 s"),
        ("three-quarter", "Three-quarter · 7.5 s"),
        ("quarter-speed", "Paired views · quarter speed"),
        ("blink-macro", "Blink · native eye macro"),
    ):
        content.append(
            f'<figure><video controls preload="metadata" playsinline src="{url(root / (stem + ".mp4"))}"></video><figcaption>{caption}</figcaption></figure>'
        )
    receipt = {
        "donor_sha256": donor_hash,
        "dna_sha256": replay["dna_sha256"],
        "maps_sha256": {key: digest(path) for key, path in files.items()},
        "views": metrics,
        "rendered_aperture_px": aperture,
        "animated_outputs_wired": len(read(root / "poses/poses.json")["maps"]),
        "animated_outputs_active": read(root / "performance.json")["active_maps"],
    }
    audit = root / "direct-parity.json"
    audit.write_text(json.dumps(receipt, indent=2))
    content.append(
        f"<h2>Evidence</h2><p>Standalone OpenRigLogic {html.escape(replay['runtime'])} reproduced the approved output digest across {replay['frames']} frames. The skin uses the cage color, tangent normal and roughness with the native animated WM and CM layers. Hidden lid, inner lip and ear-canal regions use matched native material. Facial hair and brows come from the cage transfer.</p>"
    )
    items = [
        (audit, "Parity measurements"),
        (
            baseline / "native-optics.json",
            "Locked DNA gaze and geometric iris coverage",
        ),
        (baseline / "lash-contacts.json", "Locked lash-card contact counts"),
        (root / "performance.json", "Controls and animated maps in the reel"),
        (root / "appearance/native-replay.json", "Standalone replay"),
        (root / "movies.json", "Video and audio verification"),
        (root / case["dna_name"], "Locked DNA"),
        *((path, key.title()) for key, path in files.items()),
    ]
    content.append(
        "<p>" + " · ".join(link(path, label) for path, label in items) + "</p>"
    )
    temp = page.with_suffix(".pending.html")
    temp.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'
        + subject
        + " · Direct 4K review</title><style>body{color:#eee;background:#20201f;font:16px/1.5 system-ui;max-width:1400px;margin:auto;padding:2vw}div{display:flex;gap:12px;flex-wrap:wrap}figure{margin:0 0 1rem;flex:1 1 230px}img,video{width:100%;height:auto}video{max-width:1000px}a{color:#f2c9a1}p{max-width:100ch}</style><main>"
        + "".join(content)
        + "</main></html>",
        encoding="utf8",
    )
    temp.replace(page)
    return str(page)

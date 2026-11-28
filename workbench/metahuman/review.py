"""Publish a calibrated authoring showcase from its saved images and runtime receipts."""

import html
import json
from pathlib import Path
from urllib.parse import quote

from ..portrait_parity import compare


def publish(directory):
    root = Path(directory).resolve()
    config = json.loads((root / "showcase.json").read_text())

    def url(path):
        if not path.is_file():
            raise FileNotFoundError(path)
        return quote(path.relative_to(root.parent).as_posix(), safe="/")

    def figure(path, caption):
        link = url(path)
        return f'<figure><a href="{link}"><img src="{link}" alt="{caption}"></a><figcaption>{caption}</figcaption></figure>'

    title = html.escape(config.get("character", root.name))
    media = json.loads((root / "movies.json").read_text())
    rows = [f"<h1>{title}</h1><h2>Performance</h2>"]
    for clip, receipt in media.items():
        rows.append(
            f'<figure><video controls preload="metadata" src="{url(root / (clip + ".mp4"))}"></video><figcaption>{html.escape(clip)} · {receipt["duration"]:.2f} s</figcaption></figure>'
        )

    def portraits(folder):
        current = folder / "portraits"
        if current.is_dir():
            return current
        legacy = list(folder.glob("*-frames"))
        if len(legacy) != 1:
            raise ValueError("Expected a single portrait directory")
        return legacy[0]

    old = portraits(root.parent)
    new = portraits(root)
    diff = root / "review-images"
    diff.mkdir(exist_ok=True)
    metrics = {}
    for image in sorted((new / "B").glob("*/*.png")):
        pose, filename = image.parent.name, image.name
        before = old / "B" / pose / filename
        source = old / "source" / pose / filename
        reference = source if source.is_file() else before
        panels = []
        if source.is_file():
            panels.append(figure(source, "Cage"))
        if before.is_file():
            panels.append(figure(before, "Previous fit"))
        panels.append(figure(image, "Calibrated fit"))
        if reference.is_file():
            target = diff / (pose + "-" + filename)
            metrics[pose + "/" + filename] = compare(reference, image, target)
            panels.append(figure(target, "Per-pixel difference"))
        rows.append(
            "<h3>"
            + html.escape(pose + " · " + image.stem)
            + "</h3><section>"
            + "".join(panels)
            + "</section>"
        )
    (root / "visual-differences.json").write_text(json.dumps(metrics, indent=2))
    for f in (
        "performance.json",
        "rig-verification/evaluation.json",
        "optical-verification.json",
        "lookdev/regions.json",
        "poses/poses.json",
        "movies.json",
        "showcase.json",
    ):
        if (root / f).is_file():
            rows.append(f'<p><a href="{url(root / f)}">{html.escape(f)}</a></p>')
    style = "body{background:#202020;color:#eee;max-width:1240px;margin:2rem auto;font:16px system-ui}section{display:flex;flex-wrap:wrap}figure{flex:1 1 190px;margin:.5rem}img,video{width:100%;max-width:720px}a{color:#dcc199}"
    page = root.parent / (root.name + "-review.html")
    page.write_text(
        '<!doctype html><meta charset="utf-8"><title>'
        + title
        + "</title><style>"
        + style
        + "</style>"
        + "".join(rows),
        encoding="utf8",
    )
    return str(page)

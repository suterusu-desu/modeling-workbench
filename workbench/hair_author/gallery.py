"""Offline inspection gallery with native-resolution, metadata-free WebP sharing."""

import base64
import html
import io
import re
from pathlib import Path

from PIL import Image

STYLE = """
:root{color-scheme:dark}body{background:#161818;color:#efefec;max-width:1440px;margin:auto;padding:2vw;font:16px/1.5 system-ui}
h1{font-size:2.2rem}h2{font-size:1.3rem}section{margin:2rem 0}img{max-width:100%;height:auto;display:block}
button{background:none;border:0;padding:0;color:inherit;cursor:zoom-in;text-align:left}figcaption{margin:.4em 0}
figure{margin:0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:1em}
dialog{width:95vw;max-width:none;height:92vh;border:0;background:#111;color:white}dialog main{height:90%;overflow:auto}
dialog img{max-width:none}dialog button{padding:.5em;font-size:1em;cursor:pointer}dialog::backdrop{background:#000b}td,th{text-align:left;padding:.35em .8em}th{border-bottom:1px solid #666}
"""
SCRIPT = """
const d=document.querySelector('dialog'), full=d.querySelector('img');
document.querySelectorAll('figure button').forEach(b=>b.onclick=()=>{
const im=b.querySelector('img');full.src=im.src;full.alt=im.alt;
d.querySelector('strong').textContent=im.alt;d.showModal();});
d.querySelector('button').onclick=()=>d.close();d.onclose=()=>full.removeAttribute('src');
"""


def _source(folder, relative, embedded):
    path = (folder / relative).resolve(strict=True)
    if Path(relative).is_absolute() or not path.is_relative_to(folder):
        raise ValueError("Gallery images must be local to the review")
    if not embedded:
        from urllib.parse import quote

        return quote(path.relative_to(folder).as_posix())
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        rgb.info.clear()
        buf = io.BytesIO()
        rgb.save(buf, format="WEBP", lossless=True, method=2)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def publish_gallery(
    folder,
    groups,
    summary,
    *,
    title="Damp hair · Gate 2",
    basename="review",
    table=None,
):
    """Groups are (section title, [(public caption, project-relative image)])."""
    folder = Path(folder).resolve(strict=True)
    labels = [title, summary]
    if table:
        labels.extend(str(value) for row in table for value in row)
    for heading, images in groups:
        labels.extend([heading, *(label for label, _ in images)])
    if any(
        re.search(r"(?i)(?:[a-z]:[\\/]|file://|\\\\[^\s]+|/(?:Users|home)/)", label)
        for label in labels
    ):
        raise ValueError(
            "Use public captions without local paths in the shareable review"
        )
    if not re.fullmatch("[a-z0-9-]+", basename):
        raise ValueError("Invalid gallery filename")
    for embedded, name in (
        (False, basename + ".html"),
        (True, basename + "-shareable.html"),
    ):
        sections = []
        for heading, images in groups:
            figures = []
            for label, relative in images:
                src = _source(folder, relative, embedded)
                label = html.escape(label)
                figures.append(
                    f'<figure><button><img loading="lazy" src="{src}" alt="{label}"></button><figcaption>{label}</figcaption></figure>'
                )
            sections.append(
                f'<section><h2>{html.escape(heading)}</h2><div class="grid">{"".join(figures)}</div></section>'
            )
        measurements = ""
        if table:
            rows = []
            for index, row in enumerate(table):
                tag = "td" if index else "th"
                rows.append(
                    "<tr>"
                    + "".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in row)
                    + "</tr>"
                )
            measurements = "<table>" + "".join(rows) + "</table>"
        markup = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{STYLE}</style><h1>{html.escape(title)}</h1><p>{html.escape(summary)}</p>{measurements}
{"".join(sections)}<dialog><button>Close</button> <strong></strong><main><img alt=""></main></dialog><script>{SCRIPT}</script></html>"""
        output = folder / name
        tmp = output.with_suffix(".tmp")
        tmp.write_text(markup, encoding="utf8")
        tmp.replace(output)
